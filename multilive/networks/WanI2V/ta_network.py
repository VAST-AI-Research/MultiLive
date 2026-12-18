# SPDX-License-Identifier: Apache-2.0
"""Wan 2.2 Text+Action multi-view (WanTA) and multi-view image teacher (WanMVImage) networks."""

import types
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

from multilive.networks.Wan.action import install_action_layers
from multilive.networks.Wan.network import Wan, WanVideoEncoder
from multilive.networks.WanI2V.network import WanI2V


class WanMVImage(Wan):
    """Wan 2.2 multi-view image teacher preserving the scalar timestep contract."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.expand_timesteps = False


class WanTA(WanI2V):
    """Wan 2.2 5B text+action-to-multi-view-video network with frame-aligned action cross-attention."""

    def init_vae(self):
        self.vae = WanVideoEncoder(self.model_id_or_local_path)

        # Match the Wan 2.2 VAE RMS normalization used during teacher/student training.
        def normalize(module, x):
            normalized = F.normalize(x.float(), dim=1 if module.channel_first else -1).to(x.dtype)
            return normalized * module.scale * module.gamma + module.bias

        for module in self.vae.vae.modules():
            if isinstance(module, WanRMS_norm):
                module.forward = types.MethodType(normalize, module)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.concat_mask:
            raise ValueError("WanTA requires Wan 2.2 TI2V-5B")
        install_action_layers(self.transformer)
        # Expose standard text/action conditioning without an image first-frame channel.
        self.is_i2v = False
        self.expand_timesteps = False

    def forward(self, x_t, t, condition=None, fwd_pred_type=None, **kwargs):
        # MV score queries pass a text tensor directly (no action); video/student calls pass a dict.
        conditional = isinstance(condition, dict)
        if conditional and "first_frame_cond" in condition:
            raise ValueError("WanTA does not accept an image first-frame condition")
        mask = torch.ones_like(x_t[:, 0]) if conditional else None
        timestep = self._compute_timestep_inputs(t, mask)
        text = condition["text_embeds"] if conditional else condition
        attention_kwargs = {
            key: kwargs[key]
            for key in ("view_extrinsics", "view_intrinsics", "frame_ids", "adapter_enabled")
            if kwargs.get(key) is not None
        }
        if conditional:
            action = condition["action_embeds"]
            time_ids = kwargs.get("frame_ids")
            if time_ids is None:
                time_ids = torch.arange(x_t.shape[2], device=x_t.device)
            attention_kwargs.update(action_embeds=action, action_time_ids=time_ids)
        flow = self.transformer(
            hidden_states=x_t,
            timestep=timestep,
            encoder_hidden_states=text,
            attention_kwargs=attention_kwargs,
            feature_indices=set(),
            skip_layers=kwargs.get("skip_layers"),
        )
        pred_type = fwd_pred_type or self.net_pred_type
        return self.noise_scheduler.convert_model_output(
            x_t, flow, t, src_pred_type=self.net_pred_type, target_pred_type=pred_type,
        )
