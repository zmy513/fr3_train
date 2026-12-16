"""End-to-end policy and LeRobot normalization reused at the model boundary."""
from torch import nn
from lerobot.configs.types import NormalizationMode
from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE

from models.act_policy import ActionPolicy
from models.visual_encoder import VisualEncoder


class LowDimNormalization:
    def __init__(self, core, stats, device):
        features = {**core.input_features, **core.output_features}
        modes = {"STATE": NormalizationMode.MEAN_STD, "ACTION": NormalizationMode.MEAN_STD}
        self.norm = NormalizerProcessorStep(features=features, norm_map=modes, stats=stats, device=device)
        self.unnorm = UnnormalizerProcessorStep(features=features, norm_map=modes, stats=stats, device=device)

    def state(self, value):
        return self.norm._apply_transform(value, OBS_STATE, self.norm.features[OBS_STATE].type, inverse=False)

    def action(self, value):
        return self.norm._apply_transform(value, ACTION, self.norm.features[ACTION].type, inverse=False)

    def decode(self, value):
        return self.unnorm._apply_transform(value, ACTION, self.unnorm.features[ACTION].type, inverse=True)


class FullACTPolicy(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        self.visual = VisualEncoder(cfg, pretrained)
        self.action = ActionPolicy(cfg)

    def forward(self, images, state, *, cropped=False):
        return self.predict_with_latent(images, state, cropped=cropped)[0]

    def predict_with_latent(self, images, state, action=None, padding=None, *, cropped=False, posterior=False):
        features = self.visual(*images, cropped=cropped)
        return self.action.predict_with_latent(features, state, action, padding, posterior=posterior)
