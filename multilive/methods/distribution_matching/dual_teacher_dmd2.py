# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dual-Teacher Multi-View DMD2 distillation model (MultiLive core)."""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

import multilive.utils.logging_utils as logger
from multilive.methods.common_loss import variational_score_distillation_loss
from multilive.methods.distribution_matching.dmd2 import DMD2Model
from multilive.methods.distribution_matching.mv_layout import (
    apply_mv_noise_correlation,
    make_video_branch_frame_ids,
    reshape_time_major_to_tv,
    reshape_time_major_to_view_major,
    reshape_view_major_to_time_major,
    resolve_mv_teacher_time_indices,
    select_time_slices_from_time_major,
    validate_time_major_input_shape,
)
from multilive.networks.Wan.mv_adapter_processor import (
    set_mv_selfcross_processor,
    set_wan22_mv_selfcross_processor,
)
from multilive.utils import instantiate
from multilive.utils.basic_utils import convert_cfg_to_dict
from multilive.utils.distributed import get_rank, is_rank0
from multilive.utils.mv_camera import normalize_w2c_camera_contract
from multilive.utils.mv_checkpoint import (
    load_state_into_transformer,
    load_transformer_state_dict,
)
from multilive.utils.static_text_condition import STATIC_TEXT_CONDITION_SCHEMA


def _repeat_condition_for_views(condition: Any, num_views: int) -> Any:
    if condition is None:
        return None
    if torch.is_tensor(condition):
        return condition.repeat_interleave(num_views, dim=0)
    if isinstance(condition, tuple):
        return tuple(item for item in condition for _ in range(num_views))
    if isinstance(condition, list):
        return [item for item in condition for _ in range(num_views)]
    return condition


def _repeat_condition(condition: Any, count: int) -> Any:
    if condition is None or count <= 1:
        return condition
    if torch.is_tensor(condition):
        return condition.repeat(count, *([1] * (condition.ndim - 1)))
    if isinstance(condition, tuple):
        return tuple(condition) * count
    if isinstance(condition, list):
        return list(condition) * count
    return condition


def compute_student_sampling_t_list(
    config: Any,
    noise_scheduler: Any,
    device: torch.device | str,
) -> torch.Tensor:
    """Build the shifted 4-step sampling schedule ending at t=0."""
    sample_steps = int(config.student_sample_steps)
    if sample_steps < 1:
        raise ValueError(f"student_sample_steps must be >= 1, got {sample_steps}")

    configured = config.sample_t_cfg.t_list
    if configured is None:
        t_list = noise_scheduler.get_t_list(sample_steps, device=device)
    else:
        values = list(configured)
        if len(values) != sample_steps + 1:
            raise ValueError(f"Expected {sample_steps + 1} values in t_list, got {len(values)}")
        t_list = torch.tensor(values, device=device, dtype=noise_scheduler.t_precision)
        if float(t_list.detach().max().item()) > 1.0:
            t_list = t_list / float(getattr(noise_scheduler, "num_steps", 1000))

    if getattr(config.sample_t_cfg, "time_dist_type", None) == "shifted":
        shift = float(getattr(config.sample_t_cfg, "shift", 5.0))
        t_list = t_list * shift / (t_list * (shift - 1.0) + 1.0)

    if hasattr(noise_scheduler, "safe_clamp"):
        t_list = noise_scheduler.safe_clamp(t_list, max=noise_scheduler.max_t)
    if t_list[-1].item() != 0:
        raise ValueError("sample_t_cfg.t_list must end with 0")
    return t_list


def _sample_rollout_exit_step(sample_steps: int, device: torch.device | str) -> torch.Tensor:
    """Sample a shared rollout exit step in [1, sample_steps] across distributed ranks."""
    if get_rank() == 0:
        exit_step = torch.randint(1, sample_steps + 1, (1,), device=device, dtype=torch.long)
    else:
        exit_step = torch.empty((1,), device=device, dtype=torch.long)
    if dist.is_available() and dist.is_initialized():
        dist.broadcast(exit_step, src=0)
    return exit_step.squeeze(0)


class DualTeacherDMD2Model(DMD2Model):
    """MultiLive dual-teacher DMD2 distillation model with branch-matched fake score.

    Combines:
      1. A frozen single-view video teacher (temporal dynamics & visual quality).
      2. A frozen multi-view image teacher (3D geometry & camera controllability).
      3. A single online branch-matched fake score (per-view without MV adapters on the
         video branch; joint multi-view with MV adapters on selected time slices for the
         MV branch).
      4. A 4-step SDE partial rollout student with cross-view noise correlation.
    """

    def _validate_config(self) -> None:
        validate_time_major_input_shape(
            self.config.input_shape,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        if self.config.mv_teacher_time_mode not in ("first", "first_plus_random", "all"):
            raise ValueError(
                "mv_teacher_time_mode must be 'first', 'first_plus_random', or 'all', "
                f"got {self.config.mv_teacher_time_mode!r}"
            )
        if self.config.student_sample_type != "sde":
            raise ValueError("DualTeacherDMD2Model training rollout requires student_sample_type='sde'")
        if self.config.gan_loss_weight_gen > 0:
            raise ValueError("DualTeacherDMD2Model does not use GAN loss (set gan_loss_weight_gen=0.0)")

    @staticmethod
    def _install_mv_processor(
        module: torch.nn.Module,
        processor_type: str,
        num_views: int,
    ) -> None:
        transformer = module.transformer
        if processor_type == "selfcross":
            set_mv_selfcross_processor(
                transformer,
                num_views=num_views,
                use_prope=True,
                crossview_attention_mode="full",
            )
        elif processor_type == "wan22_selfcross":
            set_wan22_mv_selfcross_processor(
                transformer,
                num_views=num_views,
                use_prope=True,
                crossview_attention_mode="full",
            )
        else:
            raise ValueError(f"Unsupported processor_type: {processor_type!r}")

    def build_model(self) -> None:
        self._validate_config()
        super().build_model()

        # Instantiate frozen multi-view image teacher.
        if self.config.load_mv_teacher:
            mv_cfg = self.config.mv_teacher if self.config.mv_teacher is not None else self.teacher_config
            logger.info("Instantiating frozen multi-view teacher")
            with self._get_meta_init_context():
                self.mv_teacher = instantiate(mv_cfg)
            self.mv_teacher.eval().requires_grad_(False)
        else:
            self.mv_teacher = None

        # Install multi-view attention processors on student, fake_score, and mv_teacher.
        self._install_mv_processor(self.net, self.config.processor_type, self.config.num_views)
        self._install_mv_processor(self.fake_score, self.config.processor_type, self.config.num_views)
        if self.mv_teacher is not None:
            self._install_mv_processor(
                self.mv_teacher,
                self.config.mv_teacher_processor_type,
                self.config.num_views,
            )

        # Load custom initialization checkpoints:
        # - With fsdp_meta_init=True, only rank 0 holds real tensors and FSDP broadcasts to other ranks.
        # - With fsdp_meta_init=False, every rank shards its local weights so all ranks must load.
        shared_ckpt = str(self.config.shared_initialization_ckpt or "")
        mv_ckpt = str(self.config.mv_teacher_checkpoint or "")
        if is_rank0() or not self.config.fsdp_meta_init:
            if shared_ckpt:
                logger.info(f"Loading shared MV initialization from {shared_ckpt}")
                shared_state = load_transformer_state_dict(shared_ckpt)
                for label, mod in (
                    ("student", self.net),
                    ("fake_score", self.fake_score),
                    ("mv_teacher", self.mv_teacher),
                ):
                    if mod is not None:
                        load_state_into_transformer(mod, shared_state, strict=True)
                        logger.info(f"Initialized {label} with {len(shared_state)} tensors")
            elif mv_ckpt and self.mv_teacher is not None:
                logger.info(f"Loading MV teacher weights from {mv_ckpt}")
                mv_state = load_transformer_state_dict(mv_ckpt)
                load_state_into_transformer(self.mv_teacher, mv_state, strict=True)
                logger.info(f"Initialized mv_teacher with {len(mv_state)} tensors")

        if self.mv_teacher is not None:
            self.mv_teacher.eval().requires_grad_(False)

    @property
    def fsdp_dict(self) -> dict[str, torch.nn.Module]:
        modules = super().fsdp_dict
        if self.config.add_mv_teacher_to_fsdp_dict and self.mv_teacher is not None:
            modules["mv_teacher"] = self.mv_teacher
        return modules

    def _normalized_view_extrinsics(self, data: dict[str, Any]) -> torch.Tensor:
        return normalize_w2c_camera_contract(
            data["view_extrinsics"],
            self.config.mv_camera_scale_normalization,
        )

    def _resolve_mv_conditions(
        self,
        condition: Any,
        neg_condition: Any,
        mv_condition: Any,
        mv_neg_condition: Any,
    ) -> tuple[Any, Any]:
        if self.config.mv_text_condition_schema == STATIC_TEXT_CONDITION_SCHEMA:
            if mv_condition is None or mv_neg_condition is None:
                raise ValueError(
                    "Static text conditioning schema requires 'mv_condition' and 'mv_neg_condition' in batch"
                )
            return mv_condition, mv_neg_condition
        return (condition if mv_condition is None else mv_condition), (
            neg_condition if mv_neg_condition is None else mv_neg_condition
        )

    # ------------------------------------------------------------------
    # Noise generation & student 4-step SDE partial rollout
    # ------------------------------------------------------------------

    def _generate_noise_and_time(
        self, real_data: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = real_data.shape[0]
        eps_student = torch.randn(batch_size, *self.input_shape, device=self.device, dtype=real_data.dtype)
        eps_student = apply_mv_noise_correlation(
            eps_student,
            rho=float(self.config.mv_initial_noise_correlation),
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        t_student = torch.full(
            (batch_size,),
            self.net.noise_scheduler.max_t,
            device=self.device,
            dtype=self.net.noise_scheduler.t_precision,
        )
        input_student = self.net.noise_scheduler.latents(noise=eps_student)

        t = self.net.noise_scheduler.sample_t(
            batch_size, **convert_cfg_to_dict(self.config.sample_t_cfg), device=self.device
        )
        eps = torch.randn_like(real_data, device=self.device, dtype=real_data.dtype)
        eps = apply_mv_noise_correlation(
            eps,
            rho=float(self.config.mv_renoise_noise_correlation),
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        return input_student, t_student, t, eps

    def _student_forward_x0(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        data: dict[str, Any],
        condition: Any = None,
    ) -> torch.Tensor:
        return self.net(
            x_t,
            t,
            condition=condition,
            fwd_pred_type="x0",
            view_extrinsics=self._normalized_view_extrinsics(data),
            view_intrinsics=data["view_intrinsics"],
            frame_ids=data["frame_ids"],
            adapter_enabled=True,
        )

    def _generate_student_x0(
        self,
        input_student: torch.Tensor,
        t_student: torch.Tensor,
        data: dict[str, Any],
        condition: Any = None,
    ) -> torch.Tensor:
        del t_student
        x = input_student
        batch_size = x.shape[0]
        t_list = compute_student_sampling_t_list(self.config, self.net.noise_scheduler, device=x.device)
        sample_steps = len(t_list) - 1
        exit_step = _sample_rollout_exit_step(sample_steps, x.device)
        exit_step_index = int(exit_step.item()) - 1

        with torch.no_grad():
            for step in range(exit_step_index):
                t_cur = t_list[step].expand(batch_size)
                x0_pred = self._student_forward_x0(x, t_cur, data, condition=condition)
                t_next = t_list[step + 1].expand(batch_size)
                eps_infer = torch.randn_like(x0_pred)
                eps_infer = apply_mv_noise_correlation(
                    eps_infer,
                    rho=float(self.config.mv_renoise_noise_correlation),
                    num_views=self.config.num_views,
                    num_latent_frames=self.config.num_latent_frames,
                )
                x = self.net.noise_scheduler.forward_process(x0_pred, eps_infer, t_next)

        t_exit = t_list[exit_step_index].expand(batch_size)
        return self._student_forward_x0(x.detach(), t_exit, data, condition=condition)

    def student_sampling_t_list(self, device: torch.device | str | None = None) -> list[float]:
        t_list = compute_student_sampling_t_list(
            self.config, self.net.noise_scheduler, device=device or self.device
        )
        return [float(t) for t in t_list.detach().cpu().tolist()]

    def _student_validation_sample(
        self,
        net: torch.nn.Module,
        noise: torch.Tensor,
        data: dict[str, Any],
        condition: Any = None,
    ) -> torch.Tensor:
        sampling_kwargs: dict[str, Any] = {}
        renoise_rho = float(self.config.wandb_visualization_renoise_noise_correlation)
        if renoise_rho > 0.0:
            sampling_kwargs["renoise_noise_fn"] = partial(
                apply_mv_noise_correlation,
                rho=renoise_rho,
                num_views=self.config.num_views,
                num_latent_frames=self.config.num_latent_frames,
            )
        return self.generator_fn(
            net=net,
            noise=noise,
            condition=condition,
            student_sample_steps=self.config.student_sample_steps,
            student_sample_type=self.config.student_sample_type,
            t_list=self.student_sampling_t_list(device=noise.device),
            precision_amp=self.precision_amp_infer,
            view_extrinsics=self._normalized_view_extrinsics(data),
            view_intrinsics=data["view_intrinsics"],
            frame_ids=data["frame_ids"],
            adapter_enabled=True,
            **sampling_kwargs,
        )

    # ------------------------------------------------------------------
    # Video & MV teacher / branch-matched fake-score forwards
    # ------------------------------------------------------------------

    def _prepare_mv_slice_inputs(
        self,
        perturbed_data: torch.Tensor,
        t: torch.Tensor,
        condition: Any,
        neg_condition: Any,
        data: dict[str, Any],
        *,
        iteration: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Any, Any, dict[str, Any]]:
        batch_size = perturbed_data.shape[0]
        time_indices = resolve_mv_teacher_time_indices(
            self.config.mv_teacher_time_mode,
            self.config.num_latent_frames,
            iteration=iteration,
            random_seed=int(self.config.mv_teacher_random_time_seed),
        )
        count = len(time_indices)
        x_slices = select_time_slices_from_time_major(
            perturbed_data,
            time_indices,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        branch_t = t.repeat(count)
        if self.config.mv_teacher_frame_id_mode == "zero":
            frame_ids = torch.zeros(
                count * batch_size,
                self.config.num_views,
                device=perturbed_data.device,
                dtype=torch.long,
            )
        elif self.config.mv_teacher_frame_id_mode == "time_index":
            frame_ids = (
                torch.tensor(time_indices, device=perturbed_data.device, dtype=torch.long)
                .repeat_interleave(batch_size)
                .unsqueeze(1)
                .expand(-1, self.config.num_views)
            )
        else:
            raise ValueError(f"Unsupported mv_teacher_frame_id_mode: {self.config.mv_teacher_frame_id_mode!r}")

        view_extrinsics = self._normalized_view_extrinsics(data)
        branch_kwargs = dict(
            view_extrinsics=_repeat_condition(view_extrinsics, count),
            view_intrinsics=_repeat_condition(data["view_intrinsics"], count),
            frame_ids=frame_ids,
            adapter_enabled=True,
        )
        return (
            x_slices,
            branch_t,
            _repeat_condition(condition, count),
            _repeat_condition(neg_condition, count),
            branch_kwargs,
        )

    def _select_mv_slices(self, x: torch.Tensor, *, iteration: int | None = None) -> torch.Tensor:
        time_indices = resolve_mv_teacher_time_indices(
            self.config.mv_teacher_time_mode,
            self.config.num_latent_frames,
            iteration=iteration,
            random_seed=int(self.config.mv_teacher_random_time_seed),
        )
        return select_time_slices_from_time_major(
            x,
            time_indices,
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
        batch_size = perturbed_data.shape[0]
        x_views = reshape_time_major_to_view_major(
            perturbed_data,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        t_views = t.repeat_interleave(self.config.num_views)
        cond_views = _repeat_condition_for_views(condition, self.config.num_views)
        frame_ids = make_video_branch_frame_ids(
            batch_size,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
            device=perturbed_data.device,
        )
        kwargs = dict(frame_ids=frame_ids, adapter_enabled=False)

        x0_cond = self.teacher(x_views, t_views, condition=cond_views, fwd_pred_type="x0", **kwargs)
        if self.config.guidance_scale is not None:
            neg_views = _repeat_condition_for_views(neg_condition, self.config.num_views)
            x0_uncond = self.teacher(x_views, t_views, condition=neg_views, fwd_pred_type="x0", **kwargs)
            x0_pred = x0_uncond + self.config.guidance_scale * (x0_cond - x0_uncond)
        else:
            x0_pred = x0_cond

        return reshape_view_major_to_time_major(
            x0_pred,
            batch_size=batch_size,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )

    @torch.no_grad()
    def _compute_mv_teacher_x0(
        self,
        perturbed_data: torch.Tensor,
        t: torch.Tensor,
        condition: Any,
        neg_condition: Any,
        data: dict[str, Any],
        *,
        iteration: int | None = None,
    ) -> torch.Tensor:
        if self.mv_teacher is None:
            raise RuntimeError("mv_teacher is not loaded")
        x_slices, branch_t, branch_cond, branch_neg, branch_kwargs = self._prepare_mv_slice_inputs(
            perturbed_data, t, condition, neg_condition, data, iteration=iteration
        )
        x0_cond = self.mv_teacher(
            x_slices, branch_t, condition=branch_cond, fwd_pred_type="x0", **branch_kwargs
        )
        if self.config.guidance_scale is not None:
            x0_uncond = self.mv_teacher(
                x_slices, branch_t, condition=branch_neg, fwd_pred_type="x0", **branch_kwargs
            )
            return x0_uncond + self.config.guidance_scale * (x0_cond - x0_uncond)
        return x0_cond

    def _compute_fake_score_video_x0(
        self,
        perturbed_data: torch.Tensor,
        t: torch.Tensor,
        condition: Any,
        data: dict[str, Any],
    ) -> torch.Tensor:
        del data
        batch_size = perturbed_data.shape[0]
        x_views = reshape_time_major_to_view_major(
            perturbed_data,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        t_views = t.repeat_interleave(self.config.num_views)
        cond_views = _repeat_condition_for_views(condition, self.config.num_views)
        frame_ids = make_video_branch_frame_ids(
            batch_size,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
            device=perturbed_data.device,
        )
        x0_pred = self.fake_score(
            x_views, t_views, condition=cond_views, fwd_pred_type="x0", frame_ids=frame_ids, adapter_enabled=False
        )
        return reshape_view_major_to_time_major(
            x0_pred,
            batch_size=batch_size,
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )

    def _compute_fake_score_mv_x0(
        self,
        perturbed_data: torch.Tensor,
        t: torch.Tensor,
        condition: Any,
        data: dict[str, Any],
        *,
        iteration: int | None = None,
    ) -> torch.Tensor:
        x_slices, branch_t, branch_cond, _, branch_kwargs = self._prepare_mv_slice_inputs(
            perturbed_data, t, condition, None, data, iteration=iteration
        )
        return self.fake_score(
            x_slices, branch_t, condition=branch_cond, fwd_pred_type="x0", **branch_kwargs
        )

    # ------------------------------------------------------------------
    # Student & branch-matched fake-score update steps
    # ------------------------------------------------------------------

    def _student_update_step(
        self,
        input_student: torch.Tensor,
        t_student: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor,
        data: dict[str, Any],
        condition: Any = None,
        neg_condition: Any = None,
        mv_condition: Any = None,
        mv_neg_condition: Any = None,
        iteration: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        mv_condition, mv_neg_condition = self._resolve_mv_conditions(
            condition, neg_condition, mv_condition, mv_neg_condition
        )
        video_w = float(self.config.video_teacher_weight)
        mv_w = float(self.config.mv_teacher_weight)

        gen_data = self._generate_student_x0(input_student, t_student, data, condition=condition)
        perturbed_data = self.net.noise_scheduler.forward_process(gen_data, eps, t)

        zero = torch.zeros((), device=gen_data.device, dtype=gen_data.dtype)
        loss = zero
        vsd_video = zero
        vsd_mv = zero

        with torch.no_grad():
            fake_video_x0 = (
                self._compute_fake_score_video_x0(perturbed_data, t, condition, data) if video_w > 0.0 else None
            )
            fake_mv_x0 = (
                self._compute_fake_score_mv_x0(perturbed_data, t, mv_condition, data, iteration=iteration)
                if mv_w > 0.0
                else None
            )

        if video_w > 0.0:
            video_teacher_x0 = self._compute_video_teacher_x0(perturbed_data, t, condition, neg_condition, data)
            vsd_video = variational_score_distillation_loss(gen_data, video_teacher_x0, fake_video_x0)
            loss = loss + video_w * vsd_video

        if mv_w > 0.0:
            mv_teacher_x0 = self._compute_mv_teacher_x0(
                perturbed_data, t, mv_condition, mv_neg_condition, data, iteration=iteration
            )
            mv_gen = self._select_mv_slices(gen_data, iteration=iteration)
            vsd_mv = variational_score_distillation_loss(mv_gen, mv_teacher_x0, fake_mv_x0)
            loss = loss + mv_w * vsd_mv

        loss_map = {
            "total_loss": loss,
            "vsd_loss": loss,
            "vsd_loss_video": vsd_video,
            "vsd_loss_mv": vsd_mv,
        }
        outputs = self._get_outputs(gen_data, input_student, condition=condition, data=data)
        return loss_map, outputs

    def _fake_score_update_step(
        self,
        input_student: torch.Tensor,
        t_student: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor,
        data: dict[str, Any],
        condition: Any = None,
        neg_condition: Any = None,
        mv_condition: Any = None,
        mv_neg_condition: Any = None,
        iteration: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        mv_condition, _ = self._resolve_mv_conditions(
            condition, neg_condition, mv_condition, mv_neg_condition
        )
        with torch.no_grad():
            gen_data = self._generate_student_x0(input_student, t_student, data, condition=condition)
            perturbed_data = self.net.noise_scheduler.forward_process(gen_data, eps, t)

        zero = torch.zeros((), device=gen_data.device, dtype=gen_data.dtype)
        dsm_video = zero
        dsm_mv = zero

        if float(self.config.video_teacher_weight) > 0.0:
            fake_video_x0 = self._compute_fake_score_video_x0(perturbed_data, t, condition, data)
            target_video = gen_data.detach().to(device=fake_video_x0.device, dtype=fake_video_x0.dtype)
            dsm_video = 0.5 * F.mse_loss(fake_video_x0, target_video, reduction="mean")

        if float(self.config.mv_teacher_weight) > 0.0:
            fake_mv_x0 = self._compute_fake_score_mv_x0(
                perturbed_data, t, mv_condition, data, iteration=iteration
            )
            target_mv = self._select_mv_slices(gen_data.detach(), iteration=iteration).to(
                device=fake_mv_x0.device, dtype=fake_mv_x0.dtype
            )
            dsm_mv = 0.5 * F.mse_loss(fake_mv_x0, target_mv, reduction="mean")

        loss = dsm_video + dsm_mv
        loss_map = {
            "total_loss": loss,
            "fake_score_loss": loss,
            "dsm_loss_video": dsm_video,
            "dsm_loss_mv": dsm_mv,
        }
        outputs = self._get_outputs(gen_data, input_student, condition=condition, data=data)
        return loss_map, outputs

    def _get_outputs(
        self,
        gen_data: torch.Tensor,
        input_student: torch.Tensor | None = None,
        condition: Any = None,
        data: dict[str, Any] | None = None,
        noise: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if data is None:
            raise ValueError("data must be provided for multi-view validation sampling")
        if noise is None:
            noise = torch.randn_like(gen_data, dtype=self.precision)
        wandb_noise = apply_mv_noise_correlation(
            noise,
            rho=float(self.config.wandb_visualization_initial_noise_correlation),
            num_views=self.config.num_views,
            num_latent_frames=self.config.num_latent_frames,
        )
        gen_rand_func = partial(
            self._student_validation_sample,
            self.net_inference,
            wandb_noise,
            data,
            condition=condition,
        )
        return {"gen_rand": gen_rand_func, "input_rand": wandb_noise, "gen_rand_train": gen_data}

    def single_train_step(
        self, data: dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        real_data, condition, neg_condition = self._prepare_training_data(data)
        mv_condition, mv_neg_condition = self._resolve_mv_conditions(
            condition, neg_condition, data.get("mv_condition"), data.get("mv_neg_condition")
        )
        if real_data is None:
            cond = data["condition"]
            batch_size = len(cond) if isinstance(cond, (list, tuple)) else cond.shape[0]
            real_data = torch.zeros([batch_size, *self.input_shape], device=self.device, dtype=self.precision)

        self._setup_grad_requirements(iteration)
        input_student, t_student, t, eps = self._generate_noise_and_time(real_data)

        if iteration % self.config.student_update_freq == 0:
            return self._student_update_step(
                input_student,
                t_student,
                t,
                eps,
                data,
                condition=condition,
                neg_condition=neg_condition,
                mv_condition=mv_condition,
                mv_neg_condition=mv_neg_condition,
                iteration=iteration,
            )
        return self._fake_score_update_step(
            input_student,
            t_student,
            t,
            eps,
            data,
            condition=condition,
            neg_condition=neg_condition,
            mv_condition=mv_condition,
            mv_neg_condition=mv_neg_condition,
            iteration=iteration,
        )
