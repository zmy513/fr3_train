"""Trainable ResNet18 wrist encoder retaining spatial keypoints."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from lerobot.policies.diffusion.modeling_diffusion import SpatialSoftmax


class LocalEncoder(nn.Module):
    def __init__(self, cfg, pretrained):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        if cfg["resnet_feature_layer"] != "layer3":
            raise ValueError("This encoder is configured for the stride-16 ResNet18 layer3")
        self.backbone = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                                      resnet.layer1, resnet.layer2, resnet.layer3)
        h, w = cfg["image_preprocessing"]["input_hw"]
        num_kp = cfg["resnet_spatial_keypoints"]
        out = cfg["camera_feature_dim"]
        self.projection = nn.Sequential(SpatialSoftmax((256, (h + 15) // 16, (w + 15) // 16), num_kp=num_kp),
                                        nn.Flatten(1), nn.Linear(2 * num_kp, out), nn.LayerNorm(out))

    def train(self, mode=True):
        super().train(mode)
        for layer in self.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def forward(self, image):
        return self.projection(self.backbone(image))
