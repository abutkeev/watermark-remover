from __future__ import annotations

import cv2
import numpy as np

from .models import OverlayModel


def remove_overlay_from_frame(
    frame: np.ndarray,
    model: OverlayModel,
    *,
    allow_deblend: bool = True,
    max_deblend_alpha: float = 0.88,
    max_fit_error: float = 0.05,
    fallback_mode: str = "keep",
    inpaint_radius: float = 3.0,
) -> np.ndarray:
    """
    Remove only pixels that have a validated reverse-alpha model.

    Safety rule: uncertain pixels are preserved by default. Inpainting is opt-in
    because a broad/incorrect mask can destroy faces, text, and fine texture.
    """
    if fallback_mode not in {"keep", "inpaint"}:
        raise ValueError("fallback_mode must be 'keep' or 'inpaint'")

    rect = model.rect
    output = frame.copy()
    roi = output[rect.y : rect.y2, rect.x : rect.x2].copy()
    roi_f = roi.astype(np.float32) / 255.0

    active = model.mask.astype(bool)
    deblend = (
        active
        & allow_deblend
        & (model.alpha >= 0.02)
        & (model.alpha <= max_deblend_alpha)
        & (model.fit_error <= max_fit_error)
    )

    if np.any(deblend):
        alpha = model.alpha[..., None]
        denominator = np.maximum(1.0 - alpha, 0.08)
        clean = (roi_f - alpha * model.rgb) / denominator
        clean = np.clip(clean, 0.0, 1.0)

        deblend3 = deblend[..., None]
        roi_f = np.where(deblend3, clean, roi_f)
        roi = np.round(roi_f * 255.0).astype(np.uint8)

    # Never mutate unresolved candidate pixels unless the caller explicitly opts
    # into destructive inpainting.
    if fallback_mode == "inpaint":
        fallback = active & ~deblend
        if np.any(fallback):
            mask8 = fallback.astype(np.uint8) * 255
            roi = cv2.inpaint(roi, mask8, inpaint_radius, cv2.INPAINT_TELEA)

    output[rect.y : rect.y2, rect.x : rect.x2] = roi
    return output


def estimate_persistent_detail(frames: list[np.ndarray]) -> np.ndarray | None:
    low = np.full(frames[0].shape, np.inf, dtype=np.float32)
    high = np.full_like(low, -np.inf)
    darkest = np.full(frames[0].shape[:2], 255, dtype=np.uint8)
    brightest = np.zeros_like(darkest)

    for frame in frames:
        color = frame.astype(np.float32)
        detail = color - cv2.GaussianBlur(color, (0, 0), sigmaX=max(5.0, min(frames[0].shape[:2]) / 17))
        np.minimum(low, detail, out=low)
        np.maximum(high, detail, out=high)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        np.minimum(darkest, gray, out=darkest)
        np.maximum(brightest, gray, out=brightest)

    moving = (brightest - darkest) >= 24
    if np.mean(moving) < 0.15:
        return None

    persistent = np.maximum(low, 0) + np.minimum(high, 0)
    supported = moving & (np.max(np.abs(persistent), axis=2) >= 6)
    if np.mean(supported) < 0.005:
        return None

    ys, xs = np.nonzero(supported)
    height, width = supported.shape
    if np.ptp(xs) < 0.25 * width or np.ptp(ys) < 0.25 * height:
        return None

    return np.where(supported[..., None], np.clip(persistent, -32, 32), 0)
