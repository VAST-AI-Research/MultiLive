from typing import Optional
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import attrs
from omegaconf import DictConfig

from multilive.utils import LazyCall as L
from multilive.configs.config import (
    BaseModelConfig,
    BaseConfig,
)
from multilive.configs.opt import BaseOptimizerConfig, BaseSchedulerConfig
from multilive.methods import DMD2Model
from multilive.configs.callbacks import (
    WANDB_CALLBACK,
    GradClip_CALLBACK,
    GPUStats_CALLBACK,
    TrainProfiler_CALLBACK,
    ParamCount_CALLBACK,
)


@attrs.define(slots=False)
class ModelConfig(BaseModelConfig):
    # Optional architecture/config for the online fake-score network. When
    # unset, DMD2 keeps using the teacher config for backward compatibility.
    # This lets large-model distillation construct fake-score from meta/config
    # without loading a redundant pretrained teacher copy before a shared
    # initialization checkpoint is applied.
    fake_score_config: DictConfig | None = None
    # optimizer and scheduler for the fake score net
    fake_score_optimizer: DictConfig = attrs.field(factory=lambda: copy.deepcopy(BaseOptimizerConfig))
    fake_score_scheduler: DictConfig = attrs.field(factory=lambda: copy.deepcopy(BaseSchedulerConfig))

    discriminator: Optional[DictConfig] = None
    # optimizer and scheduler for the discriminator
    discriminator_optimizer: DictConfig = attrs.field(factory=lambda: copy.deepcopy(BaseOptimizerConfig))
    discriminator_scheduler: DictConfig = attrs.field(factory=lambda: copy.deepcopy(BaseSchedulerConfig))

    # student update frequency
    student_update_freq: int = 5

    # weight for the GAN loss in the student update phase
    gan_loss_weight_gen: float = 0.001

    # use the same t and noise to perturb the real data and fake data
    gan_use_same_t_noise: bool = False

    # perform dsm loss in a space specified by fake_score_pred_type (None means use original net_pred_type)
    fake_score_pred_type: str | None = None

    # R1 regularization weight (0 means no R1 reg, recommended value when using R1 reg: 100-1000)
    gan_r1_reg_weight: float = 0.0
    # R1 regularization noise scale (it only takes effect when gan_r1_reg_weight > 0)
    gan_r1_reg_alpha: float = 0.1

    # When True, the multi-step student ODE always starts from pure noise (max_t) instead of
    # noising real data. This removes the dependency on real video data, enabling text-only
    # training. Must be combined with gan_loss_weight_gen=0 (no real data for discriminator).
    use_pure_noise_init: bool = False


@attrs.define(slots=False)
class Config(BaseConfig):
    model: ModelConfig = attrs.field(factory=ModelConfig)
    model_class: DictConfig = L(DMD2Model)(
        config=None,
    )


def create_config():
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

    config.dataloader_train.batch_size = 256
    config.model.discriminator_scheduler.warm_up_steps = [0]
    config.model.fake_score_scheduler.warm_up_steps = [0]
    config.model.net_scheduler.warm_up_steps = [0]
    config.model.sample_t_cfg.time_dist_type = "polynomial"

    return config
