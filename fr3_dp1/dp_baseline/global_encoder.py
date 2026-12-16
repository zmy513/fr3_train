"""A frozen DINOv2 with a trainable, position-preserving camera projection."""
import torch
from torch import nn
from transformers import Dinov2Config, Dinov2Model
from transformers.utils.logging import disable_progress_bar

from dp_baseline.config import ASSET_ROOT

DINO_REPO = "facebook/dinov2-small"
LOCAL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO_CONFIG = dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, image_size=518,
                   patch_size=14, layer_norm_eps=1e-6, num_channels=3, mlp_ratio=4,
                   qkv_bias=True, use_swiglu_ffn=False, layerscale_value=1.0, drop_path_rate=0.0)


class GlobalEncoder(nn.Module):
    def __init__(self, cfg, pretrained):
        super().__init__()
        revision = cfg["dinov2_revision"]
        disable_progress_bar()
        local = ASSET_ROOT / "dinov2-small"
        if not pretrained:
            self.backbone = Dinov2Model(Dinov2Config(**DINO_CONFIG))
        elif revision == LOCAL_REVISION and (local / "model.safetensors").is_file():
            self.backbone = Dinov2Model.from_pretrained(local, local_files_only=True)
        else:
            self.backbone = Dinov2Model.from_pretrained(DINO_REPO, revision=revision, use_safetensors=True)
        self.backbone.requires_grad_(False).eval()
        self.patch_size = self.backbone.config.patch_size
        self.width = self.backbone.config.hidden_size
        channels = cfg["dinov2_projection_channels"]
        rows, cols = cfg["dinov2_spatial_grid"]
        out = cfg["camera_feature_dim"]
        self.projection = nn.Sequential(
            nn.Conv2d(self.width, channels, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d((rows, cols)), nn.Flatten(1),
            nn.Linear(channels * rows * cols, out), nn.LayerNorm(out),
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image):
        with torch.no_grad():
            patches = self.backbone(pixel_values=image).last_hidden_state[:, 1:]
        rows, cols = (size // self.patch_size for size in image.shape[-2:])
        grid = patches.transpose(1, 2).reshape(image.shape[0], self.width, rows, cols)
        return self.projection(grid)
