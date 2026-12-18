# SPDX-License-Identifier: Apache-2.0
"""Self-contained JSONL prompt + action + camera dataloader for TA2MV training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from multilive.datasets.samplers import InfiniteSampler
from multilive.datasets.text_dataloader import (
    RandomDL3DVCameraSampler,
    load_multiview_cameras_from_json,
)
from multilive.methods.distribution_matching.mv_layout import make_time_major_frame_ids
from multilive.utils.static_text_condition import add_static_text_prefix


TA2MV_NEGATIVE_PROMPT = (
    "Vibrant colors, overexposed, static, blurry details, subtitles, style, artwork, painting, image, still, "
    "overall grayish, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
    "poorly drawn hands, poorly drawn face, deformed, disfigured, deformed limbs, fused fingers, three legs"
)


class ActionPromptDataset(Dataset):
    """Dataset reading JSONL records with ``prompt`` and ``action_texts`` fields."""

    def __init__(self, jsonl_path: str, num_latent_frames: int):
        path = Path(jsonl_path)
        if not path.is_file():
            raise FileNotFoundError(f"TA2MV JSONL dataset not found: {path}")
        self.records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                prompt = str(record.get("prompt", record.get("condition", ""))).strip()
                raw_actions = record.get("action_texts")
                if not isinstance(raw_actions, list) or not all(isinstance(a, str) for a in raw_actions):
                    raise ValueError(f"Line {line_no} of {path}: 'action_texts' must be a list of strings")
                actions = list(raw_actions)
                if not prompt:
                    raise ValueError(f"Missing prompt on line {line_no} of {path}")
                if len(actions) < num_latent_frames:
                    raise ValueError(
                        f"Line {line_no} has {len(actions)} action_texts, need >= {num_latent_frames}"
                    )
                self.records.append(
                    {
                        "prompt": prompt,
                        "action_texts": [str(a) for a in actions[:num_latent_frames]],
                    }
                )
        if not self.records:
            raise ValueError(f"No valid records found in {path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


class ActionMultiViewLoader:
    """DataLoader yielding prompt, per-latent-step action strings, and multi-view cameras."""

    def __init__(
        self,
        jsonl_path: str,
        batch_size: int = 1,
        num_views: int = 4,
        num_latent_frames: int = 21,
        camera_path: str = "",
        camera_root: str = "",
        camera_caption_dir: str = "",
        camera_clip_interval: int = 24,
        camera_seed: int = 42,
        negative_prompt: str = TA2MV_NEGATIVE_PROMPT,
        shuffle: bool = True,
        num_workers: int = 2,
        sampler_start_idx: int = 0,
    ):
        self.num_views = int(num_views)
        self.num_latent_frames = int(num_latent_frames)
        self.negative_prompt = negative_prompt

        if camera_root:
            self._camera_sampler = RandomDL3DVCameraSampler(
                root=camera_root,
                num_views=self.num_views,
                clip_interval=camera_clip_interval,
                frame_subdir="images_4",
                caption_dir=camera_caption_dir or None,
                seed=camera_seed,
            )
            self._fixed_extrinsics = None
            self._fixed_intrinsics = None
        elif camera_path:
            ext, intr = load_multiview_cameras_from_json(camera_path, self.num_views)
            # Express rig relative to view 0 (identity gauge) before center_max_radius in model.
            self._fixed_extrinsics = (ext[0] @ torch.linalg.inv(ext[0, :1])).to(torch.float32)
            self._fixed_intrinsics = intr[0].to(torch.float32)
            self._camera_sampler = None
        else:
            raise ValueError("Provide either camera_path (JSON rig) or camera_root (DL3DV directory)")

        dataset = ActionPromptDataset(jsonl_path, num_latent_frames=self.num_latent_frames)
        sampler = InfiniteSampler(dataset=dataset, shuffle=shuffle, start_idx=sampler_start_idx)

        def _collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
            bsz = len(samples)
            prompts = [s["prompt"] for s in samples]
            actions = [s["action_texts"] for s in samples]
            if self._camera_sampler is not None:
                sampled = [self._camera_sampler.sample() for _ in range(bsz)]
                ext_list = [item[0] @ torch.linalg.inv(item[0][:1]) for item in sampled]
                view_extrinsics = torch.stack(ext_list, dim=0)
                view_intrinsics = torch.stack([item[1] for item in sampled], dim=0)
            else:
                view_extrinsics = self._fixed_extrinsics[None].expand(bsz, -1, -1, -1).clone()
                view_intrinsics = self._fixed_intrinsics[None].expand(bsz, -1, -1, -1).clone()

            return {
                "condition": prompts,
                "neg_condition": [self.negative_prompt] * bsz,
                "mv_condition": [add_static_text_prefix(p) for p in prompts],
                "mv_neg_condition": [add_static_text_prefix("")] * bsz,
                "action_texts": actions,
                "view_extrinsics": view_extrinsics,
                "view_intrinsics": view_intrinsics,
                "frame_ids": make_time_major_frame_ids(
                    bsz, num_views=self.num_views, num_latent_frames=self.num_latent_frames
                ),
            }

        self.loader = DataLoader(
            dataset=dataset,
            sampler=sampler,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,
            collate_fn=_collate,
        )

    def __iter__(self):
        return iter(self.loader)
