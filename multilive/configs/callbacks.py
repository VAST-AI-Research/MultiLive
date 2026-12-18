# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from multilive.utils import LazyCall as L
from multilive.callbacks.ema import EMACallback
from multilive.callbacks.grad_clip import GradClipCallback
from multilive.callbacks.gpu_stats import GPUStatsCallback
from multilive.callbacks.param_count import ParamCountCallback
from multilive.callbacks.train_profiler import TrainProfilerCallback
from multilive.callbacks.wandb import WandbCallback


EMA_CALLBACK = dict(
    ema=L(EMACallback)(
        type="constant", beta=0.9999, gamma=16.97, ema_halflife_kimg=500, ema_rampup_ratio=0.05, start_iter=0
    ),
)

GradClip_CALLBACK = dict(
    grad_clip=L(GradClipCallback)(grad_norm=10.0, model_key="net"),
)

GPUStats_CALLBACK = dict(
    gpu_stats=L(GPUStatsCallback)(every_n=100),
)

ParamCount_CALLBACK = dict(
    param_count=L(ParamCountCallback)(),
)

TrainProfiler_CALLBACK = dict(
    train_profiler=L(TrainProfilerCallback)(every_n=100),
)

WANDB_CALLBACK = dict(
    wandb=L(WandbCallback)(sample_logging_iter=None),
)
