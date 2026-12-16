"""Global-Local vision with the pinned LeRobot DiffusionModel and sampling loop."""
from copy import copy
from dataclasses import asdict

import torch
from torch import nn
from diffusers import DDIMScheduler
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel
from lerobot.utils.constants import ACTION, OBS_STATE

from dp_baseline.visual_encoder import VisualEncoder


def official_config(cfg, device="cpu"):
    per_frame = cfg["state_dim"] + cfg["num_cameras"] * cfg["camera_feature_dim"]
    result = DiffusionConfig(
        device=device, n_obs_steps=cfg["n_obs_steps"], horizon=cfg["horizon"], n_action_steps=cfg["n_action_steps"],
        frame_stride=cfg["frame_stride"], use_tactile=False, crop_is_random=False, compile_model=False,
        input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (per_frame,))},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (cfg["action_dim"],))},
        do_mask_loss_for_padding=cfg["mask_padding"],
    )
    result.drop_n_last_frames = cfg["drop_n_last_frames"]
    return result


def resolved(cfg, device="cpu"):
    baseline, actual = DiffusionConfig(device="cpu"), official_config(cfg, device)
    keys = (
        "n_obs_steps", "horizon", "n_action_steps", "frame_stride", "drop_n_last_frames", "do_mask_loss_for_padding",
        "down_dims", "kernel_size", "n_groups", "diffusion_step_embed_dim", "use_film_scale_modulation",
        "noise_scheduler_type", "num_train_timesteps", "beta_schedule", "beta_start", "beta_end",
        "prediction_type", "clip_sample", "clip_sample_range", "compile_model", "use_tactile", "crop_is_random",
    )
    return {
        **cfg, "global_cond_dim": actual.robot_state_feature.shape[0] * actual.n_obs_steps,
        "official": {key: getattr(baseline, key) for key in keys},
        "resolved_diffusion": {key: getattr(actual, key) for key in keys},
        "optimizer": asdict(actual.get_optimizer_preset()),
        "lr_scheduler": asdict(actual.get_scheduler_preset()),
        "provenance": {
            "official_preset": "Pinned LeFlexiTac DiffusionConfig, DiffusionModel and DiffuserSchedulerConfig",
            "act": "Seed, camera order, spatial encoders, preprocessing, cache masks and episode split",
            "project": "Horizon 32, execution default 5, masking/tails, LR groups, DDIM20, validation and checkpoint cadence",
            "hardware": "Actual CUDA device, BF16 and measured micro batch reported separately",
        },
    }


class FP32DDIM(DDIMScheduler):
    def step(self, model_output, timestep, sample, **kwargs):
        with torch.autocast(sample.device.type, enabled=False):
            return super().step(model_output.float(), timestep, sample.float(), **kwargs)


class ActionPolicy(nn.Module):
    """Accept two frames of visual features and raw state, returning physical actions."""

    def __init__(self, cfg, stats, device="cpu"):
        super().__init__()
        self.cfg = cfg
        self.core = DiffusionModel(official_config(cfg, device))
        for label, key in (("state", "observation.state"), ("action", "action")):
            for bound in ("min", "max"):
                self.register_buffer(f"{label}_{bound}", torch.tensor(stats[key][bound], dtype=torch.float32))

    @staticmethod
    def span(low, high):
        diff = high - low
        return torch.where(diff == 0, torch.full_like(diff, 1e-8), diff)

    def condition(self, visual, state):
        state = 2 * (state.float() - self.state_min) / self.span(self.state_min, self.state_max) - 1
        return torch.cat((state, visual.flatten(-2).float()), dim=-1)

    def normalize(self, actions):
        return 2 * (actions.float() - self.action_min) / self.span(self.action_min, self.action_max) - 1

    def decode(self, actions):
        return (actions.float() + 1) / 2 * self.span(self.action_min, self.action_max) + self.action_min

    def loss(self, visual, state, action, pad):
        return self.core.compute_loss({
            OBS_STATE: self.condition(visual, state),
            ACTION: self.normalize(action),
            "action_is_pad": pad,
        })

    def denoise(self, visual, state, sample, timestep):
        condition = self.core._prepare_global_conditioning({OBS_STATE: self.condition(visual, state)})
        return self.core.unet(sample, timestep, global_cond=condition)

    def schedulers(self):
        training = self.core.noise_scheduler.config
        return {
            "training_ddpm": dict(training), "inference_ddim": dict(FP32DDIM.from_config(training).config),
            "ddim_steps": self.cfg["ddim_steps"], "ddim_eta": 0.0,
        }

    def sample(self, visual, state, noise=None, generator=None):
        # A shallow wrapper shares the U-Net and keeps the training DDPM unchanged.
        sampler = copy(self.core)
        sampler.noise_scheduler = FP32DDIM.from_config(self.core.noise_scheduler.config)
        sampler.num_inference_steps = self.cfg["ddim_steps"]
        condition = sampler._prepare_global_conditioning({OBS_STATE: self.condition(visual, state)})
        return sampler.conditional_sample(
            len(state), global_cond=condition, noise=noise, generator=generator,
        )

    def forward(self, visual, state, noise=None, generator=None):
        return self.decode(self.sample(visual, state, noise=noise, generator=generator))


class FullPolicy(nn.Module):
    def __init__(self, cfg, stats, pretrained=False, device="cpu"):
        super().__init__()
        self.visual = VisualEncoder(cfg, pretrained)
        self.action = ActionPolicy(cfg, stats, device)

    def encode(self, images, cropped=True):
        batch, history = images.shape[:2]
        cameras = images.flatten(0, 1).unbind(1)
        return self.visual(*cameras, cropped=cropped).unflatten(0, (batch, history))

    def forward(self, images, state, actions, mask):
        return self.action.loss(self.encode(images), state, actions, mask)

    def predict(self, images, state, noise=None, cropped=True):
        return self.action(self.encode(images, cropped), state, noise=noise)


def parameter_counts(model):
    parts = {"full": model, "action": model.action, "visual": model.visual, **model.visual.encoders}
    counts = {}
    for name, module in parts.items():
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        counts[name] = {"total": total, "trainable": trainable, "frozen": total - trainable}
    return counts
