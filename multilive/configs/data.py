# SPDX-License-Identifier: Apache-2.0

from omegaconf import DictConfig

from multilive.datasets.action_dataloader import ActionMultiViewLoader
from multilive.datasets.text_dataloader import MultiViewTextFileLoader
from multilive.utils import LazyCall as L
from multilive.utils.static_text_condition import STATIC_TEXT_CONDITION_SCHEMA


MultiViewTextOnlyVideoLoaderConfig: DictConfig = L(MultiViewTextFileLoader)(
    filepath="examples/t2mv/prompts.txt",
    batch_size=1,
    num_views=4,
    num_latent_frames=21,
    camera_path="examples/t2mv/cameras_4view.json",
    camera_root="",
    camera_clip_interval=24,
    camera_frame_subdir="images_4",
    camera_caption_dir="",
    use_camera_prompts=False,
    camera_seed=42,
    fixed_camera_from_root=False,
    fixed_camera_scene_name="",
    use_identity_cameras=False,
    mv_text_condition_schema=STATIC_TEXT_CONDITION_SCHEMA,
    mv_negative_condition_mode="static_empty",
    num_workers=2,
)

ActionMultiViewLoaderConfig: DictConfig = L(ActionMultiViewLoader)(
    jsonl_path="examples/ta2mv/examples.jsonl",
    batch_size=1,
    num_views=4,
    num_latent_frames=21,
    camera_path="examples/ta2mv/cameras_4view.json",
    camera_root="",
    camera_caption_dir="",
    camera_clip_interval=24,
    camera_seed=42,
    num_workers=2,
)
