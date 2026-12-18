#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone single-GPU 4-step MultiLive T2MV inference (Wan 2.1 1.3B).

Generates synchronized 4-view, 81-frame videos directly from a single exported
``.safetensors`` student checkpoint without FSDP.

Example:
    python scripts/infer_t2mv.py \
        --checkpoint release_checkpoints/multilive_t2mv_wan21_1.3b_81f.safetensors \
        --camera-json examples/t2mv/cameras_4view.json \
        --prompt "A beautiful Islamic girl in traditional hijab and modest clothing offers the Dua prayer, standing gracefully in a serene mosque. She has a gentle and serene expression on her face as she raises her hands towards the sky, palms facing outward. Her hijab is a soft, flowing fabric in pastel colors, and she wears a simple, elegant abaya. The background includes intricate Arabic calligraphy and geometric patterns characteristic of Islamic architecture. The lighting is warm and inviting, casting soft shadows on the walls. The scene is captured in a medium close-up, focusing on her hands and face as she prays." \
        --frames 81 \
        --seed 45 \
        --output-dir outputs/demo_t2mv
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import json
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from multilive.datasets.text_dataloader import load_multiview_cameras_from_json
from multilive.methods.distribution_matching.mv_layout import apply_mv_noise_correlation
from multilive.methods.distribution_matching.mv_layout import (
    make_time_major_frame_ids,
    reshape_time_major_to_tv,
)
from multilive.methods.model import FastGenModel
from multilive.networks.Wan.mv_adapter_processor import set_mv_selfcross_processor
from multilive.networks.Wan.network import FrameAwareWanRotaryPosEmbed, Wan
from multilive.utils.basic_utils import save_video
from multilive.utils.mv_camera import (
    MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS,
    normalize_w2c_camera_contract,
)
from multilive.utils.mv_checkpoint import load_transformer_state_dict


def build_orbit_cameras(
    num_views: int,
    *,
    span_deg: float = 90.0,
    radius: float = 2.0,
    elevation_deg: float = 0.0,
    fx: float = 0.4562626,
    fy: float = 0.8087812,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a smooth OpenGL W2C horizontal orbit rig looking at the origin."""
    if num_views < 2:
        raise ValueError(f"Orbit rig requires num_views >= 2, got {num_views}")
    if abs(span_deg) >= 360.0:
        angles = torch.linspace(0.0, span_deg, num_views + 1)[:-1] - span_deg / 2.0
    else:
        angles = torch.linspace(-span_deg / 2.0, span_deg / 2.0, num_views)
    elev = math.radians(elevation_deg)
    world_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

    w2c_list = []
    for deg in angles.tolist():
        az = math.radians(deg)
        cam_pos = torch.tensor(
            [
                radius * math.cos(elev) * math.sin(az),
                radius * math.sin(elev),
                radius * math.cos(elev) * math.cos(az),
            ],
            dtype=torch.float32,
        )
        # OpenGL camera convention: -Z forward, +Y up, +X right.
        z_axis = cam_pos / torch.linalg.norm(cam_pos).clamp(min=1e-6)
        x_axis = torch.linalg.cross(world_up, z_axis)
        x_axis = x_axis / torch.linalg.norm(x_axis).clamp(min=1e-6)
        y_axis = torch.linalg.cross(z_axis, x_axis)

        c2w = torch.eye(4, dtype=torch.float32)
        c2w[:3, 0] = x_axis
        c2w[:3, 1] = y_axis
        c2w[:3, 2] = z_axis
        c2w[:3, 3] = cam_pos
        w2c_list.append(torch.linalg.inv(c2w))

    k_mat = torch.tensor([[fx, 0.0, 0.5], [0.0, fy, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    extrinsics = torch.stack(w2c_list, dim=0).unsqueeze(0)
    intrinsics = k_mat.unsqueeze(0).expand(num_views, -1, -1).clone().unsqueeze(0)
    return extrinsics, intrinsics


def load_camera_rig(
    camera_json: str | None,
    camera_preset: str | None,
    orbit_span_deg: float,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    num_views = 4
    if camera_json:
        extrinsics, intrinsics = load_multiview_cameras_from_json(camera_json, num_views)
        return extrinsics, intrinsics, num_views
    if camera_preset == "orbit":
        extrinsics, intrinsics = build_orbit_cameras(num_views, span_deg=orbit_span_deg)
        return extrinsics, intrinsics, num_views
    raise ValueError("Provide either --camera-json or --camera-preset orbit")


def load_prompts(prompt: str | None, prompt_file: str | None, max_prompts: int | None) -> list[str]:
    if prompt:
        return [prompt]
    if prompt_file:
        lines = [
            line.strip()
            for line in Path(prompt_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if max_prompts is not None:
            lines = lines[:max_prompts]
        if not lines:
            raise ValueError(f"No non-empty prompts found in {prompt_file}")
        return lines
    raise ValueError("Provide either --prompt or --prompt-file")


def make_grid(videos: list[torch.Tensor]) -> torch.Tensor:
    """Tile 4 [C, F, H, W] view tensors into a 2x2 grid."""
    if len(videos) == 4:
        return torch.cat([torch.cat(videos[:2], dim=-1), torch.cat(videos[2:], dim=-1)], dim=-2)
    return torch.cat(videos, dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Path to exported BF16 .safetensors student checkpoint")
    parser.add_argument(
        "--base-model",
        default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        help="HuggingFace model ID or local path for Wan 2.1 T2V 1.3B Diffusers (VAE + T5 + config)",
    )
    parser.add_argument("--prompt", default=None, help="Single text prompt to generate")
    parser.add_argument("--prompt-file", default=None, help="Text file with one prompt per line")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap when using --prompt-file")
    parser.add_argument("--camera-json", default=None, help="Path to 4-view camera JSON rig")
    parser.add_argument("--camera-preset", choices=("orbit",), default=None, help="Procedural 4-view camera preset")
    parser.add_argument("--orbit-span-deg", type=float, default=90.0, help="Total azimuth span for --camera-preset orbit")
    parser.add_argument("--frames", type=int, default=81, help="Number of RGB frames per view (4k+1, default: 81)")
    parser.add_argument("--steps", type=int, default=4, help="Student denoising steps (default: 4)")
    parser.add_argument("--shift", type=float, default=5.0, help="Rectified-flow time shift (default: 5.0)")
    parser.add_argument("--init-noise-rho", type=float, default=1.0, help="Initial cross-view noise correlation [0,1]")
    parser.add_argument("--renoise-rho", type=float, default=1.0, help="SDE renoise cross-view correlation [0,1]")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (incremented per prompt)")
    parser.add_argument("--fps", type=int, default=16, help="Output video FPS")
    parser.add_argument("--quality", type=int, default=18, help="FFmpeg CRF video quality (lower is sharper)")
    parser.add_argument("--fp32-vae", action="store_true", help="Decode VAE in FP32 (default BF16 for faster/lighter decoding)")
    parser.add_argument("--output-dir", required=True, help="Output directory for view MP4s, grid.mp4, and metadata.json")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("MultiLive inference requires a CUDA GPU")
    if args.frames < 5 or (args.frames - 1) % 4 != 0:
        raise ValueError(f"--frames must satisfy 4k+1 >= 5 (e.g. 81), got {args.frames}")
    if args.steps < 1:
        raise ValueError(f"--steps must be >= 1, got {args.steps}")
    if args.shift <= 0:
        raise ValueError(f"--shift must be > 0, got {args.shift}")
    if args.fps <= 0:
        raise ValueError(f"--fps must be > 0, got {args.fps}")
    if args.quality < 0:
        raise ValueError(f"--quality must be >= 0, got {args.quality}")
    if not 0.0 <= args.init_noise_rho <= 1.0:
        raise ValueError(f"--init-noise-rho must be in [0, 1], got {args.init_noise_rho}")
    if not 0.0 <= args.renoise_rho <= 1.0:
        raise ValueError(f"--renoise-rho must be in [0, 1], got {args.renoise_rho}")
    latent_frames = (args.frames - 1) // 4 + 1

    prompts = load_prompts(args.prompt, args.prompt_file, args.max_prompts)
    extrinsics, intrinsics, num_views = load_camera_rig(
        args.camera_json, args.camera_preset, args.orbit_span_deg
    )
    extrinsics = normalize_w2c_camera_contract(extrinsics, MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Build transformer skeleton on meta device and load exported safetensors strictly.
    t0 = time.perf_counter()
    state = load_transformer_state_dict(args.checkpoint)
    with torch.device("meta"):
        net = Wan(
            model_id_or_local_path=args.base_model,
            load_pretrained=False,
            enable_logvar_linear=False,
            disable_grad_ckpt=True,
        )
        set_mv_selfcross_processor(
            net.transformer,
            num_views=num_views,
            use_prope=True,
            crossview_attention_mode="full",
        )
    net.transformer.load_state_dict(state, strict=True, assign=True)
    del state

    cfg = net.transformer.config
    net.transformer.rope = FrameAwareWanRotaryPosEmbed(
        cfg.attention_head_dim, cfg.patch_size, cfg.rope_max_seq_len
    )
    net.set_noise_schedule()
    net.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)

    # 2. Initialize text encoder & VAE; encode all prompts upfront, then offload T5 to CPU.
    net.init_preprocessors()
    net.text_encoder.to(device="cuda", dtype=torch.bfloat16)
    prompt_embeds = [net.text_encoder.encode([p], precision=torch.bfloat16) for p in prompts]
    net.text_encoder.to(device="cpu")
    torch.cuda.empty_cache()

    vae_dtype = torch.float32 if args.fp32_vae else torch.bfloat16
    net.vae.to(device="cuda", dtype=vae_dtype)

    # Shifted 4-step schedule matching training/eval contract.
    raw_t = torch.linspace(1.0, 0.0, args.steps + 1, device="cuda", dtype=torch.float64)
    shifted_t = raw_t * args.shift / (raw_t * (args.shift - 1.0) + 1.0)
    t_list = net.noise_scheduler.safe_clamp(shifted_t, max=net.noise_scheduler.max_t).tolist()

    extrinsics = extrinsics.to(device="cuda", dtype=torch.bfloat16)
    intrinsics = intrinsics.to(device="cuda", dtype=torch.bfloat16)
    frame_ids = make_time_major_frame_ids(1, num_views=num_views, num_latent_frames=latent_frames, device="cuda")

    renoise_fn = (
        partial(
            apply_mv_noise_correlation,
            rho=args.renoise_rho,
            num_views=num_views,
            num_latent_frames=latent_frames,
        )
        if args.renoise_rho > 0.0
        else None
    )

    print(
        f"[MultiLive T2MV] Loaded model in {time.perf_counter() - t0:.1f}s | "
        f"views={num_views}, frames={args.frames} (T={latent_frames}), steps={args.steps}"
    )

    records: list[dict[str, Any]] = []
    for idx, (prompt_text, cond) in enumerate(zip(prompts, prompt_embeds)):
        sample_seed = args.seed + idx
        sample_dir = out_root if len(prompts) == 1 else out_root / f"sample_{idx:03d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(sample_seed)
        torch.cuda.manual_seed_all(sample_seed)
        noise = torch.randn(1, 16, latent_frames * num_views, 60, 104, device="cuda", dtype=torch.bfloat16)
        noise = apply_mv_noise_correlation(
            noise, rho=args.init_noise_rho, num_views=num_views, num_latent_frames=latent_frames
        )

        torch.cuda.synchronize()
        t_denoise = time.perf_counter()
        latent = FastGenModel.generator_fn(
            net,
            noise,
            condition=cond,
            student_sample_steps=args.steps,
            student_sample_type="sde",
            t_list=t_list,
            precision_amp=torch.bfloat16,
            renoise_noise_fn=renoise_fn,
            view_extrinsics=extrinsics,
            view_intrinsics=intrinsics,
            frame_ids=frame_ids,
            adapter_enabled=True,
        )
        torch.cuda.synchronize()
        denoise_s = time.perf_counter() - t_denoise

        t_vae = time.perf_counter()
        packed = reshape_time_major_to_tv(latent, num_views=num_views, num_latent_frames=latent_frames)
        videos = []
        for view_idx in range(num_views):
            view_latent = packed[:, :, :, view_idx].contiguous().to(dtype=vae_dtype)
            video = net.vae.decode(view_latent)[0].float().cpu()
            save_video(video, str(sample_dir / f"view_{view_idx}.mp4"), save_as_gif=False, fps=args.fps, quality=args.quality)
            videos.append(video)
        grid = make_grid(videos)
        save_video(grid, str(sample_dir / "grid.mp4"), save_as_gif=False, fps=args.fps, quality=args.quality)
        torch.cuda.synchronize()
        vae_s = time.perf_counter() - t_vae

        rec = {
            "sample_index": idx,
            "seed": sample_seed,
            "prompt": prompt_text,
            "checkpoint": str(args.checkpoint),
            "base_model": str(args.base_model),
            "camera_source": str(args.camera_json or f"preset:{args.camera_preset}"),
            "num_views": num_views,
            "frames": args.frames,
            "fps": args.fps,
            "fp32_vae": bool(args.fp32_vae),
            "steps": args.steps,
            "timesteps": t_list,
            "init_noise_rho": args.init_noise_rho,
            "renoise_rho": args.renoise_rho,
            "denoise_seconds": round(denoise_s, 3),
            "vae_seconds": round(vae_s, 3),
            "output_dir": str(sample_dir),
        }
        records.append(rec)
        (sample_dir / "metadata.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [{idx + 1}/{len(prompts)}] seed={sample_seed} | "
            f"denoise={denoise_s:.2f}s, vae={vae_s:.2f}s -> {sample_dir / 'grid.mp4'}"
        )

    if len(records) > 1:
        (out_root / "manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
