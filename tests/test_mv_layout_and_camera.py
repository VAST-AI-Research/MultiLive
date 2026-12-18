# SPDX-License-Identifier: Apache-2.0
"""Fast CPU unit tests for multi-view layout, camera normalization, and noise correlation."""

import json
from pathlib import Path

import torch

from multilive.datasets.text_dataloader import load_multiview_cameras_from_json
from multilive.methods.distribution_matching.dual_teacher_dmd2 import apply_mv_noise_correlation
from multilive.methods.distribution_matching.mv_layout import (
    make_time_major_frame_ids,
    reshape_time_major_to_tv,
    reshape_time_major_to_view_major,
    reshape_view_major_to_time_major,
    resolve_mv_teacher_time_indices,
    select_time_slices_from_time_major,
)
from multilive.utils.mv_camera import (
    MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS,
    normalize_w2c_camera_contract,
)


def test_time_major_view_major_roundtrip():
    x = torch.randn(2, 4, 4 * 9, 8, 8)
    x_vm = reshape_time_major_to_view_major(x, num_views=4, num_latent_frames=9)
    assert x_vm.shape == (8, 4, 9, 8, 8)
    x_back = reshape_view_major_to_time_major(x_vm, batch_size=2, num_views=4, num_latent_frames=9)
    assert torch.allclose(x, x_back)


def test_select_time_slices_and_first_plus_random():
    idx_first = resolve_mv_teacher_time_indices("first", num_latent_frames=21)
    assert idx_first == (0,)
    idx_fpr = resolve_mv_teacher_time_indices("first_plus_random", num_latent_frames=21, iteration=17, random_seed=42)
    assert len(idx_fpr) == 2 and idx_fpr[0] == 0 and 1 <= idx_fpr[1] < 21

    x = torch.randn(2, 4, 4 * 21, 6, 6)
    slices = select_time_slices_from_time_major(x, idx_fpr, num_views=4, num_latent_frames=21)
    assert slices.shape == (4, 4, 4, 6, 6)


def test_frame_ids_layout():
    fids = make_time_major_frame_ids(2, num_views=4, num_latent_frames=3)
    assert fids.shape == (2, 12)
    assert fids[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]


def test_center_max_radius_camera_normalization():
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "examples/t2mv/cameras_4view.json",
        "examples/t2mv/cameras_orbit_4view.json",
        "examples/ta2mv/cameras_4view.json",
    ):
        cam_path = repo_root / rel
        ext, intr = load_multiview_cameras_from_json(str(cam_path), 4)
        assert ext.shape == (1, 4, 4, 4)
        assert intr.shape == (1, 4, 3, 3)
        norm_ext = normalize_w2c_camera_contract(ext, MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS)
        c2w = torch.linalg.inv(norm_ext[0])
        centers = c2w[:, :3, 3]
        assert torch.allclose(centers.mean(dim=0), torch.zeros(3), atol=1e-5)
        max_radius = torch.linalg.norm(centers, dim=-1).max()
        assert torch.isclose(max_radius, torch.tensor(1.0), atol=1e-5)


def test_mv_noise_correlation_properties():
    torch.manual_seed(0)
    noise = torch.randn(1, 4, 4 * 5, 8, 8)
    shared = apply_mv_noise_correlation(noise, rho=1.0, num_views=4, num_latent_frames=5)
    tv = reshape_time_major_to_tv(shared, num_views=4, num_latent_frames=5)
    for v in range(1, 4):
        assert torch.equal(tv[:, :, :, 0], tv[:, :, :, v])
    indep = apply_mv_noise_correlation(noise, rho=0.0, num_views=4, num_latent_frames=5)
    assert torch.equal(indep, noise)


def test_ta2mv_example_jsonl_schema():
    repo_root = Path(__file__).resolve().parents[1]
    lines = (repo_root / "examples/ta2mv/examples.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 1
    for line in lines:
        rec = json.loads(line)
        assert rec["prompt"]
        assert len(rec["action_texts"]) == 21
