"""Four independent camera encoders with one shared preprocessing contract."""
import torch
from torch import nn

from dp_baseline.config import CAMERAS
from dp_baseline.images import area_weights, model_images
from dp_baseline.global_encoder import GlobalEncoder
from dp_baseline.local_encoder import LocalEncoder


class VisualEncoder(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        self.preprocessing = dict(cfg["image_preprocessing"])
        self.encoders = nn.ModuleDict({
            name: (GlobalEncoder if i < 2 else LocalEncoder)(cfg, pretrained)
            for i, name in enumerate(CAMERAS)
        })
        self.register_buffer("mean", torch.tensor(self.preprocessing["mean"])[None, :, None, None])
        self.register_buffer("std", torch.tensor(self.preprocessing["std"])[None, :, None, None])
        for i, axis in enumerate(("height", "width")):
            self.register_buffer(
                f"{axis}_weights",
                area_weights(self.preprocessing["crop_hw"][i], self.preprocessing["input_hw"][i]),
                persistent=False,
            )

    def forward(self, top, side, wrist_left, wrist_right, *, cropped=False):
        images = (top, side, wrist_left, wrist_right)
        cfg = dict(self.preprocessing, _area_weights=(self.height_weights, self.width_weights))
        with torch.autocast(device_type=top.device.type, enabled=False):
            resized = model_images(images, cfg, cropped)
            inputs = [(image - self.mean) / self.std for image in resized]
        return torch.stack([self.encoders[name](image) for name, image in zip(CAMERAS, inputs, strict=True)], 1)
