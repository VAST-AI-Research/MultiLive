# SPDX-License-Identifier: Apache-2.0
"""Action-conditioned multi-view distillation (TA2MV) on Wan 2.2 5B."""

from __future__ import annotations

from typing import Any

import torch

import multilive.utils.logging_utils as logger
from multilive.methods.distribution_matching.dmd2 import DMD2Model
from multilive.methods.distribution_matching.dual_teacher_dmd2 import DualTeacherDMD2Model
from multilive.methods.distribution_matching.mv_layout import (
    reshape_time_major_to_view_major,
    reshape_view_major_to_time_major,
)
from multilive.utils import instantiate
from multilive.utils.distributed import get_rank, is_rank0
from multilive.utils.mv_checkpoint import (
    extract_mv_adapter_state_dict,
    load_state_into_transformer,
    load_transformer_state_dict,
)


class TA2MVModel(DualTeacherDMD2Model):
    """Text+Action-to-Multi-View-Video distillation using a TA2V teacher and an MV image teacher."""

    def single_train_step(
        self, data: dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        # Step-local deterministic RNG keeps resume independent of validation media logging.
        devices = [torch.cuda.current_device()] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            seed = int(self.config.ta2mv_noise_seed) + iteration * 65536 + get_rank()
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            return super().single_train_step(data, iteration)

    def _setup_grad_requirements(self, iteration: int) -> None:
        # Keep FSDP materialized parameters grad-capable across alternating student/fake steps.
        self.net.train().requires_grad_(True)
        self.fake_score.train(iteration % self.config.student_update_freq != 0).requires_grad_(True)

    def build_model(self) -> None:
        self._validate_config()
        DMD2Model.build_model(self)

        with self._get_meta_init_context():
            self.mv_teacher = instantiate(self.config.mv_teacher)
        self.mv_teacher.eval().requires_grad_(False)

        for label in ("net", "fake_score", "mv_teacher"):
            self._install_mv_processor(
                getattr(self, label),
                self.config.processor_type,
                self.config.num_views,
            )
        self.mv_teacher.requires_grad_(False)

        ta2v_ckpt = str(self.config.ta2v_checkpoint or "")
        mv_ckpt = str(self.config.mv_teacher_checkpoint or "")
        if (is_rank0() or not self.config.fsdp_meta_init) and ta2v_ckpt and mv_ckpt:
            ta2v_state = load_transformer_state_dict(ta2v_ckpt)
            mv_state = load_transformer_state_dict(mv_ckpt)
            adapter_state = extract_mv_adapter_state_dict(mv_state)
            sources = {
                "teacher": ta2v_state,
                "net": {**ta2v_state, **adapter_state},
                "fake_score": {**ta2v_state, **adapter_state},
                "mv_teacher": mv_state,
            }
            for label, state in sources.items():
                load_state_into_transformer(getattr(self, label), state, strict=True)
                logger.info(f"TA2MV initialized {label}: {len(state)} tensors")

    def _prepare_training_data(self, data: dict[str, Any]):
        if "first_frame_cond" in data or "first_frame_pixels" in data:
            raise ValueError("TA2MV does not accept an image first-frame condition")
        condition = {"text_embeds": data["condition"], "action_embeds": data["action_embeds"]}
        negative = {"text_embeds": data["neg_condition"], "action_embeds": data["neg_action_embeds"]}
        return None, condition, negative

    def _video_condition(self, condition: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        action = condition["action_embeds"]
        if action.ndim == 5:
            # Per-view action embeddings [B, T, V, K, D] -> [B*V, T, K, D].
            action = action.permute(0, 2, 1, 3, 4).flatten(0, 1).contiguous()
        else:
            # Shared action embeddings [B, T, K, D] -> [B*V, T, K, D].
            action = action.repeat_interleave(self.config.num_views, dim=0)
        return {
            "text_embeds": condition["text_embeds"].repeat_interleave(self.config.num_views, dim=0),
            "action_embeds": action,
        }

    def _video_prediction(
        self,
        module: torch.nn.Module,
        perturbed_data: torch.Tensor,
        t: torch.Tensor,
        condition: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        x_views = reshape_time_major_to_view_major(
            perturbed_data,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        pred = module(
            x_views,
            t.repeat_interleave(self.config.num_views),
            condition=self._video_condition(condition),
            adapter_enabled=False,
            fwd_pred_type="x0",
        )
        return reshape_view_major_to_time_major(
            pred,
            batch_size=perturbed_data.shape[0],
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )

    @torch.no_grad()
    def _compute_video_teacher_x0(
        self,
        perturbed_data: torch.Tensor,
        t: torch.Tensor,
        condition: Any,
        neg_condition: Any,
        data: dict[str, Any],
    ) -> torch.Tensor:
        del data
        pred = self._video_prediction(self.teacher, perturbed_data, t, condition)
        if self.config.guidance_scale is not None:
            neg = self._video_prediction(self.teacher, perturbed_data, t, neg_condition)
            return neg + self.config.guidance_scale * (pred - neg)
        return pred

    def _compute_fake_score_video_x0(
        self,
        perturbed_data: torch.Tensor,
        t: torch.Tensor,
        condition: Any,
        data: dict[str, Any],
    ) -> torch.Tensor:
        del data
        return self._video_prediction(self.fake_score, perturbed_data, t, condition)
