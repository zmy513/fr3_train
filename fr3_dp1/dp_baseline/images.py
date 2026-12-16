"""Identical physical crop and area resize for datasets and offline inference."""
import cv2
import numpy as np
import torch

from dp_baseline.config import CAMERAS


def crop_rgb(frame, camera, preprocessing):
    if frame.shape != (*preprocessing["raw_hw"], 3) or frame.dtype != np.uint8:
        raise ValueError(f"{camera}: expected raw RGB uint8 HWC, got {frame.shape}/{frame.dtype}")
    top, bottom, left, right = preprocessing["roi"][camera]
    result = frame[top:bottom, left:right]
    if list(result.shape[:2]) != preprocessing["crop_hw"]:
        raise ValueError(f"{camera}: invalid crop {result.shape}")
    return result


def resize_rgb(frame, preprocessing):
    height, width = preprocessing["input_hw"]
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def model_images(images, cfg, cropped):
    """Convert four raw or pre-cropped batched RGB tensors to resized NCHW."""
    out = []
    for name, image in zip(CAMERAS, images, strict=True):
        if image.ndim != 4:
            raise ValueError(f"{name}: expected batched images")
        if not cropped:
            if image.dtype != torch.uint8 or tuple(image.shape[1:]) != (*cfg["raw_hw"], 3):
                raise ValueError(f"{name}: expected raw RGB uint8 in BHWC layout")
            top, bottom, left, right = cfg["roi"][name]
            image = image[:, top:bottom, left:right].permute(0, 3, 1, 2)
        elif tuple(image.shape[1:]) != (3, *cfg["crop_hw"]):
            raise ValueError(f"{name}: expected cropped RGB in BCHW layout")
        if image.dtype == torch.uint8:
            image = image.float().div_(255)
        else:
            image = image.float()
        # Explicit overlap weights implement area resize for fractional ratios.
        h_weights, w_weights = cfg["_area_weights"]
        image = torch.matmul(h_weights, image)
        image = torch.matmul(image, w_weights.T)
        out.append(image)
    return out


def area_weights(src, dst):
    edges = torch.arange(dst + 1, dtype=torch.float64) * (src / dst)
    pixel = torch.arange(src, dtype=torch.float64)
    overlap = torch.minimum(edges[1:, None], pixel + 1) - torch.maximum(edges[:-1, None], pixel)
    return (overlap.clamp_min(0) / (src / dst)).float()
