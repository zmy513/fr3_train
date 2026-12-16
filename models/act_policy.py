"""LeFlexiTac ACT with four distinct camera tokens."""
from dataclasses import asdict

from torch import nn
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.utils.constants import ACTION, OBS_STATE

from fr3_act._act_adapter import ACT, act_loss


def core_config(cfg):
    return ACTConfig(
        input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (cfg["state_dim"],))},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (cfg["action_dim"],))},
        n_obs_steps=cfg["n_obs_steps"], chunk_size=cfg["chunk_size"], n_action_steps=cfg["n_action_steps"],
        use_tactile=cfg["use_tactile"], temporal_ensemble_coeff=cfg["temporal_ensemble_coeff"],
    )


def resolved_act(cfg):
    baseline, actual = ACTConfig(), core_config(cfg)
    keys = ("n_obs_steps", "chunk_size", "n_action_steps", "dim_model", "n_heads", "dim_feedforward",
            "n_encoder_layers", "n_decoder_layers", "use_vae", "latent_dim", "n_vae_encoder_layers",
            "dropout", "kl_weight", "feedforward_activation", "pre_norm", "use_tactile",
            "temporal_ensemble_coeff", "optimizer_lr", "optimizer_weight_decay", "optimizer_lr_backbone",
            "vision_backbone", "pretrained_backbone_weights", "replace_final_stride_with_dilation")
    defaults = {key: getattr(baseline, key) for key in keys}
    used = {key: getattr(actual, key) for key in keys}
    used.update(vision_backbone="four independent Global-Local camera encoders",
                pretrained_backbone_weights="DINOv2 ViT-S/14 and ResNet18 IMAGENET1K_V1",
                replace_final_stride_with_dilation=None, scheduler=cfg["scheduler"])
    return {"upstream": defaults, "project": used, "optimizer_preset": asdict(actual.get_optimizer_preset())}


class ActionPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = core_config(cfg)
        self.model = ACT(self.cfg, camera_feature_dim=cfg["camera_feature_dim"], num_cameras=cfg["num_cameras"])

    def forward(self, features, state):
        return self.predict_with_latent(features, state)[0]

    def predict_with_latent(self, features, state, action=None, padding=None, *, posterior=False):
        batch = {OBS_STATE: state, "observation.camera_tokens": features}
        if action is not None:
            batch.update({ACTION: action, "action_is_pad": padding})
        return self.model(batch, posterior=posterior)

    def loss(self, prediction, posterior, action, padding):
        return act_loss({ACTION: action, "action_is_pad": padding}, prediction, *posterior, self.cfg.kl_weight)
