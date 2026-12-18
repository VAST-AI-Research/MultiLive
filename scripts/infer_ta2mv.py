#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone single-GPU 4-step MultiLive TA2MV inference (Wan 2.2 5B, Text + Action -> 4-View Video).

Loads a single exported BF16 ``.safetensors`` checkpoint without FSDP.

Example (using a bundled example JSONL record):
    python scripts/infer_ta2mv.py \
        --checkpoint release_checkpoints/multilive_ta2mv_wan22_5b.safetensors \
        --example-jsonl examples/ta2mv/examples.jsonl --example-index 0 \
        --camera-json examples/ta2mv/cameras_4view.json \
        --output-dir outputs/demo_ta2mv

Example (explicit prompt + action JSON):
    python scripts/infer_ta2mv.py \
        --checkpoint release_checkpoints/multilive_ta2mv_wan22_5b.safetensors \
        --prompt "A character is swimming in the ocean towards a large rocky cliff, with the camera positioned at water level, capturing both above and below the surface." \
        --action-json examples/ta2mv/action_81f_ocean.json \
        --camera-json examples/ta2mv/cameras_4view.json \
        --seed 238 \
        --output-dir outputs/demo_ta2mv_ocean
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import json
import sys
import time
from functools import partial
from pathlib import Path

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
from multilive.networks.Wan.mv_adapter_processor import set_wan22_mv_selfcross_processor
from multilive.networks.Wan.network import FrameAwareWanRotaryPosEmbed
from multilive.networks.WanI2V.ta_network import WanTA
from multilive.utils.basic_utils import save_video
from multilive.utils.mv_camera import (
    MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS,
    normalize_w2c_camera_contract,
)
from multilive.utils.mv_checkpoint import load_transformer_state_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Path to exported BF16 .safetensors TA2MV checkpoint")
    parser.add_argument(
        "--base-model",
        default="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        help="HuggingFace model ID or local path for Wan 2.2 TI2V 5B Diffusers (VAE + T5 + config)",
    )
    parser.add_argument("--example-jsonl", default=None, help="Optional JSONL with paired prompt & action_texts")
    parser.add_argument("--example-index", type=int, default=0, help="0-based index into --example-jsonl")
    parser.add_argument("--prompt", default=None, help="Text prompt describing the scene")
    parser.add_argument("--action-json", default=None, help="JSON list of action strings (one per latent frame)")
    parser.add_argument(
        "--action-text",
        default=None,
        help="Shorthand: repeat one action string (e.g. 'forward look_left_slow') for every latent frame",
    )
    parser.add_argument("--camera-json", required=True, help="Path to 4-view camera JSON rig")
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Number of RGB frames (4k+1, default: 81; inferred from action length if omitted).",
    )
    parser.add_argument("--steps", type=int, default=4, help="Student denoising steps (default: 4)")
    parser.add_argument("--shift", type=float, default=5.0, help="Rectified-flow time shift (default: 5.0)")
    parser.add_argument("--init-noise-rho", type=float, default=1.0, help="Initial cross-view noise correlation [0,1]")
    parser.add_argument("--renoise-rho", type=float, default=1.0, help="SDE renoise cross-view correlation [0,1]")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (defaults to JSONL seed or 42)")
    parser.add_argument("--fps", type=int, default=24, help="Output video FPS (default: 24)")
    parser.add_argument("--quality", type=int, default=18, help="FFmpeg CRF video quality")
    parser.add_argument("--output-dir", required=True, help="Output directory for view MP4s, grid.mp4, and metadata.json")
    return parser.parse_args()


def resolve_prompt_and_actions(args: argparse.Namespace) -> tuple[str, list[str], int, int]:
    prompt = args.prompt
    actions: list[str] | None = None
    seed = args.seed

    if args.example_jsonl:
        lines = [ln.strip() for ln in Path(args.example_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not 0 <= args.example_index < len(lines):
            raise IndexError(f"--example-index {args.example_index} out of range (0..{len(lines) - 1})")
        rec = json.loads(lines[args.example_index])
        if prompt is None:
            prompt = str(rec.get("prompt", rec.get("condition", ""))).strip()
        if args.action_json is None and args.action_text is None:
            raw_actions = rec.get("action_texts")
            if not isinstance(raw_actions, list) or not all(isinstance(a, str) for a in raw_actions):
                raise ValueError("JSONL record 'action_texts' must be a JSON list of strings")
            actions = list(raw_actions)
        if seed is None and "seed" in rec:
            seed = int(rec["seed"])

    if not prompt:
        raise ValueError("Provide --prompt or --example-jsonl")

    if args.action_json:
        loaded = json.loads(Path(args.action_json).read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or not all(isinstance(v, str) for v in loaded):
            raise ValueError("--action-json must contain a JSON list of strings")
        actions = loaded

    if args.frames is not None:
        if args.frames < 5 or (args.frames - 1) % 4 != 0:
            raise ValueError(f"--frames must satisfy 4k+1 >= 5 (e.g. 81), got {args.frames}")
        latent_frames = (args.frames - 1) // 4 + 1
        if actions is None:
            text = args.action_text if args.action_text is not None else "forward"
            actions = [text] * latent_frames
        elif len(actions) < latent_frames:
            raise ValueError(f"Action list has {len(actions)} entries, need >= {latent_frames} for {args.frames} frames")
        else:
            actions = actions[:latent_frames]
        frames = args.frames
    else:
        if actions is None:
            latent_frames = 21
            text = args.action_text if args.action_text is not None else "forward"
            actions = [text] * latent_frames
        else:
            if len(actions) < 2:
                raise ValueError(f"Action list must have >= 2 latent steps (>= 5 frames), got {len(actions)}")
            latent_frames = len(actions)
        frames = 4 * (latent_frames - 1) + 1

    return prompt, actions, frames, (42 if seed is None else seed)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("TA2MV inference requires a CUDA GPU")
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

    prompt, actions, frames, seed = resolve_prompt_and_actions(args)
    latent_frames = len(actions)
    num_views = 4

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build WanTA skeleton on meta device and strictly load exported safetensors.
    t0 = time.perf_counter()
    state = load_transformer_state_dict(args.checkpoint)
    with torch.device("meta"):
        net = WanTA(
            model_id_or_local_path=args.base_model,
            load_pretrained=False,
            enable_logvar_linear=False,
            disable_grad_ckpt=True,
        )
        set_wan22_mv_selfcross_processor(net.transformer, num_views=num_views)
    net.transformer.load_state_dict(state, strict=True, assign=True)
    del state

    cfg = net.transformer.config
    net.transformer.rope = FrameAwareWanRotaryPosEmbed(
        cfg.attention_head_dim, cfg.patch_size, cfg.rope_max_seq_len
    )
    net.set_noise_schedule()
    net.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)

    # 2. Encode scene prompt and per-latent-step action tokens, then offload T5 to CPU.
    net.init_preprocessors()
    net.text_encoder.to(device="cuda", dtype=torch.bfloat16)
    text_embeds = net.text_encoder.encode([prompt], precision=torch.bfloat16)
    action_embeds = net.text_encoder.encode(actions, precision=torch.bfloat16, max_length=16)[None]
    net.text_encoder.to(device="cpu")
    torch.cuda.empty_cache()

    net.vae.to(device="cuda", dtype=torch.bfloat16)
    condition = {"text_embeds": text_embeds, "action_embeds": action_embeds}

    # 3. Camera rig normalization (relative to view 0 + center_max_radius).
    extrinsics, intrinsics = load_multiview_cameras_from_json(args.camera_json, num_views)
    extrinsics = normalize_w2c_camera_contract(
        extrinsics @ torch.linalg.inv(extrinsics[:, :1]),
        MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS,
    )
    extrinsics = extrinsics.to(device="cuda", dtype=torch.bfloat16)
    intrinsics = intrinsics.to(device="cuda", dtype=torch.bfloat16)

    # 4. 4-step shifted SDE rollout.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    noise = torch.randn(1, 48, latent_frames * num_views, 30, 52, device="cuda", dtype=torch.bfloat16)
    noise = apply_mv_noise_correlation(
        noise, rho=args.init_noise_rho, num_views=num_views, num_latent_frames=latent_frames
    )

    raw_t = torch.linspace(1.0, 0.0, args.steps + 1, device="cuda", dtype=torch.float64)
    shifted_t = raw_t * args.shift / (raw_t * (args.shift - 1.0) + 1.0)
    t_list = net.noise_scheduler.safe_clamp(shifted_t, max=net.noise_scheduler.max_t).tolist()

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
        f"[MultiLive TA2MV] Loaded model in {time.perf_counter() - t0:.1f}s | "
        f"views={num_views}, frames={frames} (T={latent_frames}), seed={seed}"
    )

    torch.cuda.synchronize()
    t_denoise = time.perf_counter()
    latent = FastGenModel.generator_fn(
        net,
        noise,
        condition=condition,
        student_sample_steps=args.steps,
        student_sample_type="sde",
        t_list=t_list,
        precision_amp=torch.bfloat16,
        renoise_noise_fn=renoise_fn,
        view_extrinsics=extrinsics,
        view_intrinsics=intrinsics,
        frame_ids=make_time_major_frame_ids(1, num_views=num_views, num_latent_frames=latent_frames, device="cuda"),
        adapter_enabled=True,
    )
    torch.cuda.synchronize()
    denoise_s = time.perf_counter() - t_denoise

    t_vae = time.perf_counter()
    packed = reshape_time_major_to_tv(latent, num_views=num_views, num_latent_frames=latent_frames)
    videos = []
    for view_idx in range(num_views):
        video = net.vae.decode(packed[:, :, :, view_idx].contiguous())[0].float().cpu()
        save_video(video, str(out_dir / f"view_{view_idx}.mp4"), save_as_gif=False, fps=args.fps, quality=args.quality)
        videos.append(video)
    grid = torch.cat([torch.cat(videos[:2], dim=-1), torch.cat(videos[2:], dim=-1)], dim=-2)
    save_video(grid, str(out_dir / "grid.mp4"), save_as_gif=False, fps=args.fps, quality=args.quality)
    torch.cuda.synchronize()
    vae_s = time.perf_counter() - t_vae

    meta = {
        "prompt": prompt,
        "action_texts": actions,
        "checkpoint": str(args.checkpoint),
        "base_model": str(args.base_model),
        "camera_json": str(args.camera_json),
        "seed": seed,
        "num_views": num_views,
        "frames": frames,
        "steps": args.steps,
        "timesteps": t_list,
        "init_noise_rho": args.init_noise_rho,
        "renoise_rho": args.renoise_rho,
        "fps": args.fps,
        "denoise_seconds": round(denoise_s, 3),
        "vae_seconds": round(vae_s, 3),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"  Done: denoise={denoise_s:.2f}s, vae={vae_s:.2f}s -> {out_dir / 'grid.mp4'}")


if __name__ == "__main__":
    main()
