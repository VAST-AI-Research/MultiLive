# SPDX-License-Identifier: Apache-2.0
"""MultiLive T2MV: 4-step Wan 2.1 1.3B dual-teacher multi-view video distillation."""

import copy
import os

import multilive.configs.methods.config_dual_teacher_dmd2 as base_dmd2
from multilive.configs.data import MultiViewTextOnlyVideoLoaderConfig
from multilive.configs.net import Wan_1_3B_Config
from multilive.utils.mv_camera import MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS
from multilive.utils.static_text_condition import STATIC_TEXT_CONDITION_SCHEMA


def create_config():
    config = base_dmd2.create_config()

    # Networks: frozen Wan 2.1 video teacher loads official pretrained weights;
    # student, fake_score, and mv_teacher share initialization from the MV teacher checkpoint.
    config.model.teacher = copy.deepcopy(Wan_1_3B_Config)
    config.model.teacher.load_pretrained = True

    config.model.net = copy.deepcopy(Wan_1_3B_Config)
    config.model.mv_teacher = copy.deepcopy(Wan_1_3B_Config)
    shared_ckpt = os.environ.get("MV_TEACHER_CKPT", "")
    config.model.shared_initialization_ckpt = shared_ckpt
    config.model.mv_teacher_checkpoint = shared_ckpt
    if shared_ckpt:
        config.model.net.load_pretrained = False
        config.model.mv_teacher.load_pretrained = False

    config.model.precision = "bfloat16"
    config.model.num_views = 4
    config.model.num_latent_frames = 21  # 81 RGB frames
    config.model.input_shape = [16, 4 * 21, 60, 104]  # [C, T*V, H/8, W/8] for 480x832

    config.model.processor_type = "selfcross"
    config.model.mv_teacher_processor_type = "selfcross"
    config.model.video_teacher_weight = 1.0
    config.model.mv_teacher_weight = 0.5
    config.model.mv_teacher_time_mode = "first_plus_random"
    config.model.mv_teacher_random_time_seed = 42
    config.model.mv_teacher_frame_id_mode = "zero"
    config.model.mv_camera_scale_normalization = MV_CAMERA_NORMALIZATION_CENTER_MAX_RADIUS
    config.model.mv_text_condition_schema = STATIC_TEXT_CONDITION_SCHEMA
    config.model.mv_negative_condition_mode = "static_empty"

    # Cross-view noise correlation: train with (init=0.0, renoise=1.0), validate with (1.0, 1.0).
    config.model.mv_initial_noise_correlation = 0.0
    config.model.mv_renoise_noise_correlation = 1.0
    config.model.wandb_visualization_initial_noise_correlation = 1.0
    config.model.wandb_visualization_renoise_noise_correlation = 1.0

    # 4-step shifted SDE DMD2 schedule (pure-noise init, no GAN loss).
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

    # Optimizers.
    config.model.net_optimizer.lr = 1e-5
    config.model.net_optimizer.betas = (0.0, 0.999)
    config.model.fake_score_optimizer.lr = 1e-5
    config.model.fake_score_optimizer.betas = (0.0, 0.999)

    # Dataloader: defaults to bundled examples; set CAMERA_ROOT for a multi-view camera scene directory.
    config.dataloader_train = copy.deepcopy(MultiViewTextOnlyVideoLoaderConfig)
    config.dataloader_train.filepath = os.environ.get("PROMPT_FILE", "examples/t2mv/prompts.txt")
    config.dataloader_train.camera_path = os.environ.get("CAMERA_JSON", "examples/t2mv/cameras_4view.json")
    config.dataloader_train.camera_root = os.environ.get("CAMERA_ROOT", "")
    config.dataloader_train.camera_caption_dir = os.environ.get("CAMERA_CAPTION_DIR", "")
    config.dataloader_train.num_views = 4
    config.dataloader_train.num_latent_frames = 21

    # Trainer & logging.
    config.log_config.project = "multilive"
    config.log_config.group = "t2mv_wan21_1_3b"
    config.log_config.name = "t2mv_wan21_1_3b"
    config.log_config.wandb_mode = "offline"
    config.trainer.fsdp = True
    config.trainer.ddp = False
    config.trainer.seed = 42
    config.trainer.val_seed = 42
    config.trainer.max_iter = 50000
    config.trainer.save_ckpt_iter = 1000
    config.trainer.logging_iter = 50
    config.trainer.validation_iter = 500
    config.trainer.callbacks.wandb.fps = 16
    return config
