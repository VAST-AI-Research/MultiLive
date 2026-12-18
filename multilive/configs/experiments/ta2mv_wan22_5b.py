# SPDX-License-Identifier: Apache-2.0
"""MultiLive TA2MV: 4-step Wan 2.2 5B action-conditioned multi-view distillation."""

import copy
import os

import multilive.configs.methods.config_dual_teacher_dmd2 as base_dmd2
from multilive.configs.data import ActionMultiViewLoaderConfig
from multilive.configs.net import Wan22_MVImage_5B_Config, Wan22_TA_5B_Config
from multilive.methods.distribution_matching.ta2mv import TA2MVModel
from multilive.utils import LazyCall as L
from multilive.utils.mv_camera import MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS
from multilive.utils.static_text_condition import STATIC_TEXT_CONDITION_SCHEMA


def create_config():
    config = base_dmd2.create_config()
    config.model_class = L(TA2MVModel)(config=None)

    config.model.net = copy.deepcopy(Wan22_TA_5B_Config)
    config.model.teacher = copy.deepcopy(Wan22_TA_5B_Config)
    config.model.fake_score_config = copy.deepcopy(Wan22_TA_5B_Config)
    config.model.mv_teacher = copy.deepcopy(Wan22_MVImage_5B_Config)

    config.model.ta2v_checkpoint = os.environ.get("TA2V_TEACHER_CKPT", "")
    config.model.mv_teacher_checkpoint = os.environ.get("WAN22_MV_TEACHER_CKPT", "")
    config.model.shared_initialization_ckpt = ""

    config.model.precision = "bfloat16"
    config.model.num_views = 4
    config.model.num_latent_frames = 21  # 81 RGB frames
    config.model.input_shape = [48, 4 * 21, 30, 52]  # Wan 2.2 TI2V-5B 480x832 latent shape

    config.model.processor_type = "wan22_selfcross"
    config.model.mv_teacher_processor_type = "wan22_selfcross"
    config.model.video_teacher_weight = 1.0
    config.model.mv_teacher_weight = 0.5
    config.model.mv_teacher_time_mode = "first"
    config.model.mv_teacher_frame_id_mode = "zero"
    config.model.mv_camera_scale_normalization = MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS
    config.model.mv_text_condition_schema = STATIC_TEXT_CONDITION_SCHEMA
    config.model.mv_negative_condition_mode = "static_empty"

    config.model.mv_initial_noise_correlation = 0.0
    config.model.mv_renoise_noise_correlation = 0.0
    config.model.wandb_visualization_initial_noise_correlation = 1.0
    config.model.wandb_visualization_renoise_noise_correlation = 1.0

    config.model.use_pure_noise_init = True
    config.model.gan_loss_weight_gen = 0.0
    config.model.student_update_freq = 5
    config.model.student_sample_steps = 4
    config.model.student_sample_type = "sde"
    config.model.guidance_scale = 5.0
    config.model.fake_score_pred_type = "x0"
    config.model.sample_t_cfg.time_dist_type = "shifted"
    config.model.sample_t_cfg.shift = 5.0
    config.model.sample_t_cfg.min_t = 0.001
    config.model.sample_t_cfg.max_t = 0.999
    config.model.sample_t_cfg.t_list = [1000, 750, 500, 250, 0]

    config.model.net_optimizer.lr = 1e-5
    config.model.net_optimizer.betas = (0.0, 0.999)
    config.model.fake_score_optimizer.lr = 1e-5
    config.model.fake_score_optimizer.betas = (0.0, 0.999)

    config.dataloader_train = copy.deepcopy(ActionMultiViewLoaderConfig)
    config.dataloader_train.jsonl_path = os.environ.get("TA2MV_DATA_JSONL", "examples/ta2mv/examples.jsonl")
    config.dataloader_train.camera_path = os.environ.get("CAMERA_JSON", "examples/ta2mv/cameras_4view.json")
    config.dataloader_train.camera_root = os.environ.get("CAMERA_ROOT", "")
    config.dataloader_train.num_views = 4
    config.dataloader_train.num_latent_frames = 21

    config.log_config.project = "multilive"
    config.log_config.group = "ta2mv_wan22_5b"
    config.log_config.name = "ta2mv_wan22_5b"
    config.log_config.wandb_mode = "offline"
    config.trainer.fsdp = True
    config.trainer.ddp = False
    config.trainer.fsdp_cpu_offload_modules = ["teacher", "mv_teacher"]
    config.trainer.seed = 42
    config.trainer.val_seed = 42
    config.trainer.max_iter = 50000
    config.trainer.save_ckpt_iter = 2000
    config.trainer.logging_iter = 50
    config.trainer.validation_iter = 500
    config.trainer.callbacks.wandb.fps = 24
    return config
