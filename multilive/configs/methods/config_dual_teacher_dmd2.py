# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import attrs
from omegaconf import DictConfig

from multilive.configs.callbacks import (
    GPUStats_CALLBACK,
    GradClip_CALLBACK,
    ParamCount_CALLBACK,
    TrainProfiler_CALLBACK,
    WANDB_CALLBACK,
)
from multilive.configs.methods.config_dmd2 import Config as DMD2Config
from multilive.configs.methods.config_dmd2 import ModelConfig as DMD2ModelConfig
from multilive.methods.distribution_matching.dual_teacher_dmd2 import DualTeacherDMD2Model
from multilive.utils import LazyCall as L
from multilive.utils.mv_camera import MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS
from multilive.utils.static_text_condition import STATIC_TEXT_CONDITION_SCHEMA


@attrs.define(slots=False)
class ModelConfig(DMD2ModelConfig):
    # Frozen multi-view image teacher config (defaults to teacher config when None).
    mv_teacher: Optional[DictConfig] = None
    load_mv_teacher: bool = True
    add_mv_teacher_to_fsdp_dict: bool = True

    # Unified safetensors (or .ckpt) initialization paths.
    # For T2MV, shared_initialization_ckpt initializes student, fake_score, and mv_teacher together.
    shared_initialization_ckpt: str = ""
    mv_teacher_checkpoint: str = ""
    # For TA2MV (Wan 2.2 5B), video teacher/backbone comes from ta2v_checkpoint and MV adapter from mv_teacher_checkpoint.
    ta2v_checkpoint: str = ""

    # Multi-view attention processor type: "selfcross" (Wan 2.1) or "wan22_selfcross" (Wan 2.2).
    processor_type: str = "selfcross"
    mv_teacher_processor_type: str = "selfcross"

    # Multi-view video geometry.
    num_views: int = 4
    num_latent_frames: int = 21

    # Dual-teacher VSD branch weights.
    video_teacher_weight: float = 1.0
    mv_teacher_weight: float = 0.5

    # Temporal support for MV image teacher supervision: "first", "first_plus_random", or "all".
    mv_teacher_time_mode: str = "first_plus_random"
    mv_teacher_random_time_seed: int = 42
    mv_teacher_frame_id_mode: str = "zero"

    # Camera & text conditioning contracts.
    mv_camera_scale_normalization: str = MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS
    mv_text_condition_schema: str = STATIC_TEXT_CONDITION_SCHEMA
    mv_negative_condition_mode: str = "static_empty"

    # Cross-view noise correlation: training uses independent init (0.0) + shared renoise (1.0).
    mv_initial_noise_correlation: float = 0.0
    mv_renoise_noise_correlation: float = 1.0
    wandb_visualization_initial_noise_correlation: float = 1.0
    wandb_visualization_renoise_noise_correlation: float = 1.0

    # Deterministic per-iteration RNG seed used by TA2MV.
    ta2mv_noise_seed: int = 42


@attrs.define(slots=False)
class Config(DMD2Config):
    model: ModelConfig = attrs.field(factory=ModelConfig)
    model_class: DictConfig = L(DualTeacherDMD2Model)(config=None)


def create_config() -> Config:
    config = Config()
    config.trainer.callbacks = DictConfig(
        {
            **GradClip_CALLBACK,
            **GPUStats_CALLBACK,
            **TrainProfiler_CALLBACK,
            **ParamCount_CALLBACK,
            **WANDB_CALLBACK,
        }
    )
    config.model.discriminator_scheduler.warm_up_steps = [0]
    config.model.fake_score_scheduler.warm_up_steps = [0]
    config.model.net_scheduler.warm_up_steps = [0]
    config.model.gan_loss_weight_gen = 0.0
    return config
