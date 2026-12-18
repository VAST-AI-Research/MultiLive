# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info

from multilive.datasets.samplers import InfiniteSampler
WAN_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
    "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
    "fused fingers, still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)
PRESET_CONSTANTS = {"neg_prompt_wan": WAN_NEGATIVE_PROMPT, "empty_string": ""}
from multilive.methods.distribution_matching.mv_layout import make_time_major_frame_ids
from multilive.utils.distributed import get_rank
from multilive.utils.static_text_condition import (
    RAW_TEXT_CONDITION_SCHEMA,
    STATIC_TEXT_CONDITION_SCHEMA,
    add_static_text_prefix,
)


def load_multiview_cameras_from_json(
    path: str,
    num_views: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a fixed multi-view camera rig from multi-view camera JSON."""
    with open(path, "r") as f:
        data = json.load(f)

    if isinstance(data, list):
        if len(data) < num_views:
            raise ValueError(f"Need >= {num_views} cameras, got {len(data)}")
        w2c_list = []
        k_list = []
        for cam in data[:num_views]:
            w2c_list.append(torch.tensor(cam["w2c"], dtype=torch.float32))
            k_list.append(torch.tensor(cam["K"], dtype=torch.float32))
        view_extrinsics = torch.stack(w2c_list).unsqueeze(0)
        view_intrinsics = torch.stack(k_list).unsqueeze(0)
        if device is not None:
            view_extrinsics = view_extrinsics.to(device)
            view_intrinsics = view_intrinsics.to(device)
        return view_extrinsics, view_intrinsics

    if isinstance(data, dict) and "frames" in data:
        frames = data["frames"]
        total = len(frames)
        if total < num_views:
            raise ValueError(f"Need >= {num_views} frames, got {total}")

        required_intrinsics = ("w", "h", "fl_x", "fl_y", "cx", "cy")
        missing = [key for key in required_intrinsics if key not in data]
        if missing:
            raise ValueError(f"Missing camera intrinsics keys: {missing}")

        indices = np.linspace(0, total - 1, num_views, dtype=int)
        img_w, img_h = float(data["w"]), float(data["h"])
        fl_x, fl_y = float(data["fl_x"]), float(data["fl_y"])
        cx, cy = float(data["cx"]), float(data["cy"])
        k_norm = torch.tensor(
            [
                [fl_x / img_w, 0.0, cx / img_w],
                [0.0, fl_y / img_h, cy / img_h],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        w2c_list = []
        k_list = []
        for index in indices:
            c2w = torch.tensor(frames[int(index)]["transform_matrix"], dtype=torch.float32)
            if c2w.shape == (3, 4):
                bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
                c2w = torch.cat([c2w, bottom], dim=0)
            w2c_list.append(torch.linalg.inv(c2w))
            k_list.append(k_norm.clone())

        view_extrinsics = torch.stack(w2c_list).unsqueeze(0)
        view_intrinsics = torch.stack(k_list).unsqueeze(0)
        if device is not None:
            view_extrinsics = view_extrinsics.to(device)
            view_intrinsics = view_intrinsics.to(device)
        return view_extrinsics, view_intrinsics

    keys = list(data.keys()) if isinstance(data, dict) else type(data).__name__
    raise ValueError(f"Unrecognized camera JSON format (keys: {keys})")


@dataclass(frozen=True)
class _CameraSceneRecord:
    scene_dir: Path
    approx_num_frames: int


@dataclass(frozen=True)
class _CameraFrame:
    image_path: Path
    c2w: np.ndarray


@dataclass
class _CameraSceneData:
    intrinsics: np.ndarray
    image_hw: tuple[int, int]
    frames: list[_CameraFrame]


def _load_rgb_tensor(path: Path, target_size: tuple[int, int]) -> torch.Tensor:
    target_height, target_width = target_size
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize((target_width, target_height), resample=Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32).copy()
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().div_(127.5).sub_(1.0)


def _caption_scene_hash(caption_path: Path) -> str:
    stem = caption_path.name[:-4]
    dash_idx = stem.find("-")
    return stem[:dash_idx] if dash_idx > 0 else stem


def _select_fixed_scene_record_from_root(
    root: str,
    frame_subdir: str,
    caption_dir: str,
    seed: int | None,
    scene_name: str = "",
) -> _CameraSceneRecord:
    root_path = Path(root)
    rng = random.Random(seed)

    if scene_name:
        candidates = [root_path / scene_name]
    elif caption_dir:
        scene_names = sorted({_caption_scene_hash(path) for path in Path(caption_dir).glob("*.txt")})
        rng.shuffle(scene_names)
        candidates = [root_path / scene_name for scene_name in scene_names]
    else:
        candidates = [path for path in root_path.iterdir() if path.is_dir()]
        rng.shuffle(candidates)

    for scene_dir in candidates:
        transforms_path = scene_dir / "transforms.json"
        image_dir = scene_dir / frame_subdir
        if not transforms_path.is_file() or not image_dir.is_dir():
            continue
        try:
            has_png = any(path.name.endswith(".png") for path in image_dir.iterdir())
        except OSError:
            continue
        if has_png:
            return _CameraSceneRecord(scene_dir=scene_dir, approx_num_frames=1)

    raise RuntimeError(f"No valid fixed DL3DV scene found under {root_path}")


class RandomDL3DVCameraSampler:
    """Sample camera clips with the deterministic scene/start/direction policy."""

    def __init__(
        self,
        root: str,
        num_views: int,
        clip_interval: int = 24,
        frame_subdir: str = "images_4",
        caption_dir: str = "",
        prompt_template: str = "",
        seed: int | None = None,
        max_retry: int = 20,
        scene_records: list[_CameraSceneRecord] | None = None,
    ):
        self.root = Path(root)
        self.num_views = int(num_views)
        self.clip_interval = int(clip_interval)
        self.frame_subdir = frame_subdir
        self.caption_dir = Path(caption_dir) if caption_dir else None
        self.prompt_template = prompt_template
        self.seed = seed
        self.max_retry = int(max_retry)
        self._rng_by_worker: dict[int, random.Random] = {}
        self._caption_scene_hashes = None if scene_records is not None else self._collect_caption_scene_hashes()
        self._scene_records = scene_records if scene_records is not None else self._collect_scenes()
        self._scene_weights = [scene.approx_num_frames for scene in self._scene_records]
        if not self._scene_records:
            raise RuntimeError(f"No valid DL3DV scenes found under {self.root}")

    def _rng(self):
        if self.seed is None:
            return random
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        stream_id = get_rank() * max(1, num_workers) + worker_id
        if stream_id not in self._rng_by_worker:
            self._rng_by_worker[stream_id] = random.Random(int(self.seed) + stream_id)
        return self._rng_by_worker[stream_id]

    def _rand_choice(self, items: list, weights: list[int]):
        return self._rng().choices(items, weights=weights, k=1)[0]

    def _randint(self, low: int, high: int) -> int:
        return self._rng().randint(low, high)

    def _collect_caption_scene_hashes(self) -> set[str] | None:
        if self.caption_dir is None:
            return None
        scene_hashes = set()
        for caption_path in self.caption_dir.glob("*.txt"):
            stem = caption_path.name[:-4]
            if (self.root / stem).is_dir():
                scene_hashes.add(stem)
            else:
                scene_hashes.add(_caption_scene_hash(caption_path))
        return scene_hashes

    def _collect_scenes(self) -> list[_CameraSceneRecord]:
        records = []
        for scene_dir in sorted(self.root.iterdir()):
            if not scene_dir.is_dir():
                continue
            if self._caption_scene_hashes is not None and scene_dir.name not in self._caption_scene_hashes:
                continue
            transforms_path = scene_dir / "transforms.json"
            image_dir = scene_dir / self.frame_subdir
            if not transforms_path.is_file() or not image_dir.is_dir():
                continue
            try:
                approx_num_frames = sum(1 for name in image_dir.iterdir() if name.name.endswith(".png"))
            except OSError:
                continue
            if approx_num_frames > 0:
                records.append(_CameraSceneRecord(scene_dir=scene_dir, approx_num_frames=approx_num_frames))
        return records

    def _resolve_frame_path(self, scene_dir: Path, rel_path: str) -> Path | None:
        rel = Path(rel_path)
        candidates = [
            scene_dir / rel,
            scene_dir / self.frame_subdir / rel.name,
        ]
        if len(rel.parts) >= 2:
            candidates.append(scene_dir / self.frame_subdir / Path(*rel.parts[1:]))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    @lru_cache(maxsize=128)
    def _load_scene_data(self, scene_dir_str: str) -> _CameraSceneData:
        scene_dir = Path(scene_dir_str)
        with (scene_dir / "transforms.json").open("r") as f:
            meta = json.load(f)

        intrinsics = np.array(
            [
                [meta["fl_x"], 0.0, meta["cx"]],
                [0.0, meta["fl_y"], meta["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        image_hw = (int(meta["h"]), int(meta["w"]))
        frames = []
        for frame in meta["frames"]:
            image_path = self._resolve_frame_path(scene_dir, frame["file_path"])
            if image_path is None:
                continue
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float32)
            if c2w.shape == (4, 4):
                frames.append(_CameraFrame(image_path=image_path, c2w=c2w))
        return _CameraSceneData(intrinsics=intrinsics, image_hw=image_hw, frames=frames)

    def _build_text(self, scene_name: str, frame: _CameraFrame | None = None) -> str:
        if self.caption_dir is not None:
            scene_caption = self.caption_dir / f"{scene_name}.txt"
            if scene_caption.is_file():
                return scene_caption.read_text().strip()
            if frame is not None:
                frame_caption = self.caption_dir / f"{scene_name}-{frame.image_path.name}.txt"
                if frame_caption.is_file():
                    return frame_caption.read_text().strip()
        if self.prompt_template:
            return self.prompt_template.format(scene=scene_name)
        return ""

    @staticmethod
    def _make_w2c_intrinsics(
        c2ws: list[np.ndarray],
        intrinsics: np.ndarray,
        image_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c2w = torch.as_tensor(np.stack(c2ws, axis=0), dtype=torch.float32)
        w2c = torch.linalg.inv(c2w)
        image_h, image_w = image_hw
        k = torch.tensor(
            [
                [float(intrinsics[0, 0]) / float(image_w), 0.0, float(intrinsics[0, 2]) / float(image_w)],
                [0.0, float(intrinsics[1, 1]) / float(image_h), float(intrinsics[1, 2]) / float(image_h)],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        return w2c, k.unsqueeze(0).expand(len(c2ws), 3, 3).clone()

    def _sample_with_rng(
        self,
        rng,
    ) -> tuple[torch.Tensor, torch.Tensor, str, list[_CameraFrame], str]:
        last_err = None
        for _ in range(self.max_retry):
            scene = rng.choices(self._scene_records, weights=self._scene_weights, k=1)[0]
            try:
                scene_data = self._load_scene_data(str(scene.scene_dir))
                num_frames = len(scene_data.frames)
                if num_frames < self.num_views:
                    raise RuntimeError(
                        f"Scene {scene.scene_dir.name} has {num_frames} valid frames, need >= {self.num_views}"
                    )
                start = rng.randint(0, num_frames - 1)
                direction = -1 if rng.randint(0, 1) == 0 else 1
                frame_ids = [
                    (start + direction * view_idx * self.clip_interval) % num_frames
                    for view_idx in range(self.num_views)
                ]
                if len(set(frame_ids)) < self.num_views:
                    fallback_interval = max(1, num_frames // self.num_views)
                    frame_ids = [
                        (start + direction * view_idx * fallback_interval) % num_frames
                        for view_idx in range(self.num_views)
                    ]
                sampled_frames = [scene_data.frames[frame_id] for frame_id in frame_ids]
                c2ws = [frame.c2w for frame in sampled_frames]
                view_extrinsics, view_intrinsics = self._make_w2c_intrinsics(
                    c2ws,
                    scene_data.intrinsics,
                    scene_data.image_hw,
                )
                text = self._build_text(scene.scene_dir.name, frame=sampled_frames[0])
                return view_extrinsics, view_intrinsics, text, sampled_frames, scene.scene_dir.name
            except (OSError, ValueError, RuntimeError) as err:
                last_err = err
                continue
        raise RuntimeError(f"Failed to sample DL3DV cameras after {self.max_retry} retries. Last error: {last_err}")

    def sample(self) -> tuple[torch.Tensor, torch.Tensor, str]:
        view_extrinsics, view_intrinsics, text, _, _ = self._sample_with_rng(self._rng())
        return view_extrinsics, view_intrinsics, text

    def sample_with_images(
        self,
        global_sample_index: int,
        target_size: tuple[int, int],
    ) -> dict[str, object]:
        if self.seed is None:
            raise ValueError("sample_with_images requires an explicit camera seed")
        if global_sample_index < 0:
            raise ValueError("global_sample_index must be non-negative")
        rng = random.Random(int(self.seed) + int(global_sample_index))
        view_extrinsics, view_intrinsics, text, frames, scene_name = self._sample_with_rng(rng)
        return {
            "images": torch.stack([_load_rgb_tensor(frame.image_path, target_size) for frame in frames]),
            "view_extrinsics": view_extrinsics,
            "view_intrinsics": view_intrinsics,
            "text": text,
            "scene_name": scene_name,
            "image_paths": [str(frame.image_path) for frame in frames],
        }


class TextFileDataset(Dataset):
    """A simple dataset that reads text prompts from a plain .txt file (one prompt per line)."""

    def __init__(self, filepath: str):
        with open(filepath, "r") as f:
            self.prompts = [line.strip() for line in f if line.strip()]
        if len(self.prompts) == 0:
            raise ValueError(f"No prompts found in {filepath}")

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> str:
        return self.prompts[idx]


class _PromptlessDataset(Dataset):
    """Tiny placeholder dataset when prompts come from sampled DL3DV scenes."""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int) -> str:
        del idx
        return ""


class _GlobalSampleIndexDataset(Dataset):
    """Expose sampler indices as data for stateless, resumable scene sampling."""

    def __len__(self) -> int:
        return 2**31 - 1

    def __getitem__(self, idx: int) -> int:
        return int(idx)


class TextFileLoader:
    """Dataloader that reads text prompts from a plain .txt file.

    Yields batches of the form::

        {
            "condition":     ["prompt A", "prompt B", ...],   # raw text strings
            "neg_condition": ["<neg>",    "<neg>",    ...],   # fixed negative prompt
        }

    Designed for text-only DMD2 training (use_pure_noise_init=True) where no
    real video or latent data is required.

    Args:
        filepath:          Path to the .txt file (one prompt per line).
        batch_size:        Number of prompts per batch.
        neg_condition:     Negative prompt string repeated for every sample in the batch.
                           Defaults to the standard WAN negative prompt.
        shuffle:           Whether to shuffle prompts across epochs. Default: True.
        num_workers:       DataLoader worker count. Default: 2.
        sampler_start_idx: Starting index for resumable iteration. Default: 0.
    """

    def __init__(
        self,
        filepath: str,
        batch_size: int,
        neg_condition: str = PRESET_CONSTANTS["neg_prompt_wan"],
        shuffle: bool = True,
        num_workers: int = 2,
        sampler_start_idx: int = 0,
    ):
        self._neg_condition = neg_condition
        dataset = TextFileDataset(filepath)
        sampler = InfiniteSampler(dataset=dataset, shuffle=shuffle, start_idx=sampler_start_idx)

        def _collate(batch):
            return {
                "condition": list(batch),
                "neg_condition": [self._neg_condition] * len(batch),
            }

        self.loader = DataLoader(
            dataset=dataset,
            sampler=sampler,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,  # strings cannot be pinned to CUDA memory
            collate_fn=_collate,
        )

    def __iter__(self):
        return iter(self.loader)


class MultiViewTextFileLoader:
    """Dataloader that adds deterministic multi-view camera metadata to text prompts."""

    def __init__(
        self,
        filepath: str,
        batch_size: int,
        neg_condition: str = PRESET_CONSTANTS["neg_prompt_wan"],
        mv_negative_condition_mode: str = "standard",
        mv_text_condition_schema: str = STATIC_TEXT_CONDITION_SCHEMA,
        num_views: int = 4,
        num_latent_frames: int = 21,
        camera_path: str = "",
        camera_root: str = "",
        camera_clip_interval: int = 24,
        camera_frame_subdir: str = "images_4",
        camera_caption_dir: str = "",
        camera_prompt_template: str = "",
        use_camera_prompts: bool = True,
        camera_seed: int | None = 42,
        camera_max_retry: int = 20,
        fixed_camera_from_root: bool = False,
        fixed_camera_scene_name: str = "",
        use_identity_cameras: bool = False,
        shuffle: bool = True,
        num_workers: int = 2,
        sampler_start_idx: int = 0,
    ):
        if mv_text_condition_schema not in (STATIC_TEXT_CONDITION_SCHEMA, RAW_TEXT_CONDITION_SCHEMA):
            raise ValueError(
                "Unsupported multi-view text conditioning schema: "
                f"got {mv_text_condition_schema!r}"
            )
        if mv_text_condition_schema == RAW_TEXT_CONDITION_SCHEMA and mv_negative_condition_mode != "standard":
            raise ValueError(
                "Raw-caption multi-view conditioning requires "
                "mv_negative_condition_mode='standard'"
            )
        if mv_negative_condition_mode not in ("standard", "static_empty"):
            raise ValueError(
                "mv_negative_condition_mode must be 'standard' or 'static_empty', "
                f"got {mv_negative_condition_mode!r}"
            )
        self._neg_condition = neg_condition
        self._mv_negative_condition_mode = mv_negative_condition_mode
        self._mv_text_condition_schema = mv_text_condition_schema
        self._num_views = num_views
        self._num_latent_frames = num_latent_frames
        self._fixed_camera_metadata = None

        if use_identity_cameras:
            self._view_extrinsics = torch.eye(4, dtype=torch.float32).expand(1, num_views, 4, 4).clone()
            self._view_intrinsics = torch.eye(3, dtype=torch.float32).expand(1, num_views, 3, 3).clone()
            self._camera_sampler = None
            self._use_camera_prompts = False
        elif camera_root:
            fixed_scene_records = None
            if fixed_camera_from_root:
                fixed_scene_records = [
                    _select_fixed_scene_record_from_root(
                        camera_root,
                        frame_subdir=camera_frame_subdir,
                        caption_dir=camera_caption_dir,
                        seed=camera_seed,
                        scene_name=fixed_camera_scene_name,
                    )
                ]
            camera_sampler = RandomDL3DVCameraSampler(
                root=camera_root,
                num_views=num_views,
                clip_interval=camera_clip_interval,
                frame_subdir=camera_frame_subdir,
                caption_dir=camera_caption_dir,
                prompt_template=camera_prompt_template,
                seed=camera_seed,
                max_retry=camera_max_retry,
                scene_records=fixed_scene_records,
            )
            if fixed_camera_from_root:
                view_extrinsics, view_intrinsics, camera_text = camera_sampler.sample()
                self._view_extrinsics = view_extrinsics.unsqueeze(0).to(dtype=torch.float32, device="cpu")
                self._view_intrinsics = view_intrinsics.unsqueeze(0).to(dtype=torch.float32, device="cpu")
                self._camera_sampler = None
                self._use_camera_prompts = False
                self._fixed_camera_metadata = {
                    "camera_root": camera_root,
                    "camera_seed": camera_seed,
                    "camera_clip_interval": camera_clip_interval,
                    "camera_frame_subdir": camera_frame_subdir,
                    "camera_caption_dir": camera_caption_dir,
                    "scene_name": fixed_scene_records[0].scene_dir.name,
                    "requested_scene_name": fixed_camera_scene_name,
                    "camera_text_preview": camera_text[:200],
                }
            else:
                self._view_extrinsics = None
                self._view_intrinsics = None
                self._use_camera_prompts = use_camera_prompts
                self._camera_sampler = camera_sampler
        else:
            if not camera_path:
                raise ValueError("camera_root or camera_path is required when use_identity_cameras=False")
            self._view_extrinsics, self._view_intrinsics = load_multiview_cameras_from_json(
                camera_path,
                num_views,
                device=None,
            )
            self._view_extrinsics = self._view_extrinsics.to(dtype=torch.float32, device="cpu")
            self._view_intrinsics = self._view_intrinsics.to(dtype=torch.float32, device="cpu")
            self._camera_sampler = None
            self._use_camera_prompts = False

        dataset = _PromptlessDataset() if self._use_camera_prompts else TextFileDataset(filepath)
        sampler = InfiniteSampler(dataset=dataset, shuffle=shuffle, start_idx=sampler_start_idx)

        def _collate(batch):
            batch_size = len(batch)
            if self._camera_sampler is not None:
                camera_batch = [self._camera_sampler.sample() for _ in range(batch_size)]
                view_extrinsics = torch.stack([item[0] for item in camera_batch], dim=0)
                view_intrinsics = torch.stack([item[1] for item in camera_batch], dim=0)
                conditions = [item[2] for item in camera_batch] if self._use_camera_prompts else list(batch)
            else:
                view_extrinsics = self._view_extrinsics.expand(batch_size, num_views, 4, 4).clone()
                view_intrinsics = self._view_intrinsics.expand(batch_size, num_views, 3, 3).clone()
                conditions = list(batch)
            raw_conditions = [str(condition) for condition in conditions]
            mv_negative = "" if self._mv_negative_condition_mode == "static_empty" else self._neg_condition
            if self._mv_text_condition_schema == STATIC_TEXT_CONDITION_SCHEMA:
                mv_conditions = [add_static_text_prefix(condition) for condition in raw_conditions]
                mv_neg_conditions = [add_static_text_prefix(mv_negative)] * batch_size
            else:
                mv_conditions = raw_conditions
                mv_neg_conditions = [mv_negative] * batch_size
            return {
                "condition": raw_conditions,
                "neg_condition": [self._neg_condition] * batch_size,
                "mv_condition": mv_conditions,
                "mv_neg_condition": mv_neg_conditions,
                "caption_raw": raw_conditions,
                "view_extrinsics": view_extrinsics,
                "view_intrinsics": view_intrinsics,
                "frame_ids": make_time_major_frame_ids(
                    batch_size,
                    num_views=self._num_views,
                    num_latent_frames=self._num_latent_frames,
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
