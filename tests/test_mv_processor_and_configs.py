# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MultiLive configs, dataloaders, and MV checkpoint normalization."""

from pathlib import Path

import torch
from safetensors.torch import save_file

from multilive.configs.experiments import t2mv_wan21_1_3b, ta2mv_wan22_5b
from multilive.datasets.action_dataloader import ActionMultiViewLoader
from multilive.datasets.text_dataloader import MultiViewTextFileLoader
from multilive.utils.mv_checkpoint import (
    extract_mv_adapter_state_dict,
    load_transformer_state_dict,
)


def test_experiment_configs_construct_cleanly():
    t2mv_cfg = t2mv_wan21_1_3b.create_config()
    assert t2mv_cfg.model.num_views == 4
    assert t2mv_cfg.model.num_latent_frames == 21
    assert t2mv_cfg.model.input_shape == [16, 84, 60, 104]
    assert t2mv_cfg.model.mv_teacher_time_mode == "first_plus_random"

    ta2mv_cfg = ta2mv_wan22_5b.create_config()
    assert ta2mv_cfg.model.num_views == 4
    assert ta2mv_cfg.model.num_latent_frames == 21
    assert ta2mv_cfg.model.input_shape == [48, 84, 30, 52]
    assert ta2mv_cfg.model.processor_type == "wan22_selfcross"


def test_bundled_dataloaders_yield_valid_batches():
    repo_root = Path(__file__).resolve().parents[1]
    t2mv_loader = MultiViewTextFileLoader(
        filepath=str(repo_root / "examples/t2mv/prompts.txt"),
        batch_size=1,
        num_views=4,
        num_latent_frames=21,
        camera_path=str(repo_root / "examples/t2mv/cameras_4view.json"),
        mv_negative_condition_mode="static_empty",
        num_workers=0,
    )
    batch = next(iter(t2mv_loader))
    assert batch["view_extrinsics"].shape == (1, 4, 4, 4)
    assert batch["view_intrinsics"].shape == (1, 4, 3, 3)
    assert batch["frame_ids"].shape == (1, 84)
    assert batch["mv_condition"][0].startswith("[Static] ")
    assert batch["mv_neg_condition"][0] == "[Static] "

    ta2mv_loader = ActionMultiViewLoader(
        jsonl_path=str(repo_root / "examples/ta2mv/examples.jsonl"),
        batch_size=1,
        num_views=4,
        num_latent_frames=21,
        camera_path=str(repo_root / "examples/ta2mv/cameras_4view.json"),
        num_workers=0,
    )
    abatch = next(iter(ta2mv_loader))
    assert len(abatch["action_texts"][0]) == 21
    assert abatch["view_extrinsics"].shape == (1, 4, 4, 4)
    assert abatch["frame_ids"].shape == (1, 84)


def test_safetensors_checkpoint_prefix_normalization(tmp_path):
    fake_state = {
        "model.transformer.patch_embedding.weight": torch.randn(4, 4),
        "transformer.blocks.0.attn1.processor.to_q_cross.weight": torch.randn(4, 4),
        "vae.encoder.weight": torch.randn(2, 2),
    }
    ckpt = tmp_path / "dummy.safetensors"
    save_file(fake_state, str(ckpt))

    loaded = load_transformer_state_dict(ckpt)
    assert set(loaded.keys()) == {
        "patch_embedding.weight",
        "blocks.0.attn1.processor.to_q_cross.weight",
    }
    adapter = extract_mv_adapter_state_dict(loaded)
    assert list(adapter.keys()) == ["blocks.0.attn1.processor.to_q_cross.weight"]
