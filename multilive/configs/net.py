# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from omegaconf import DictConfig

from multilive.utils import LazyCall as L
from multilive.networks.Wan.network import Wan
from multilive.networks.WanI2V.ta_network import WanTA, WanMVImage


WAN21_DEFAULT_MODEL_ID = os.environ.get("WAN21_MODEL_PATH", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
WAN22_DEFAULT_MODEL_ID = os.environ.get("WAN22_MODEL_PATH", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")

Wan_Kwargs = dict(
    r_timestep=False,
    disable_grad_ckpt=False,
    enable_logvar_linear=False,
    r_embedder_init="pretrained",
    time_cond_replace=False,
    norm_temb=False,
    net_pred_type="flow",
    schedule_type="rf",
    load_pretrained=True,
)

Wan_1_3B_Config: DictConfig = L(Wan)(
    model_id_or_local_path=WAN21_DEFAULT_MODEL_ID,
    **Wan_Kwargs,
)

Wan22_TA_5B_Config: DictConfig = L(WanTA)(
    model_id_or_local_path=WAN22_DEFAULT_MODEL_ID,
    load_pretrained=False,
    enable_logvar_linear=False,
    use_fsdp_checkpoint=True,
    fsdp_shard_transformer_root=True,
)

Wan22_MVImage_5B_Config: DictConfig = L(WanMVImage)(
    model_id_or_local_path=WAN22_DEFAULT_MODEL_ID,
    load_pretrained=False,
    enable_logvar_linear=False,
    use_fsdp_checkpoint=True,
    fsdp_shard_transformer_root=True,
)
