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


def _estimate_repeated_detail(
    frames: list[np.ndarray], moving: np.ndarray, baseline: np.ndarray
) -> np.ndarray | None:
    height, width = moving.shape
    scale = min(1.0, 480 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    reduced = [
        cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        for frame in frames
    ]
    motion = cv2.resize(moving.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)

    def estimate(sigma: float, threshold: float) -> tuple[np.ndarray, np.ndarray]:
        detail = np.stack([
            frame - cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma)
            for frame in reduced
        ])
        low, high = np.percentile(detail, (20, 80), axis=0)
        stable = np.maximum(low, 0) + np.minimum(high, 0)
        first = np.median(detail[::2], axis=0)
        second = np.median(detail[1::2], axis=0)
        agreeing = np.sign(first) == np.sign(second)
        correction = np.sign(first) * np.minimum(np.abs(first), np.abs(second))
        support = motion & (np.max(np.abs(stable), axis=2) >= threshold)
        return np.where(agreeing, correction, 0).astype(np.float32), support

    detail, support = estimate(max(2.0, min(size) / 34), 4.0)
    ys, xs = np.nonzero(support)
    if np.mean(support) < 0.015 or np.ptp(xs) < 0.65 * size[0] or np.ptp(ys) < 0.65 * size[1]:
        return None

    # Only use a wider color estimate when finer detail independently confirms the layer.
    if np.mean(np.any(baseline != 0, axis=2)) >= 0.02 and np.mean(support) >= 0.2:
        detail, support = estimate(max(3.0, min(size) / 11), 4.0)

    detail = np.where(support[..., None], np.clip(detail, -32, 32), 0)
    detail = cv2.resize(detail, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.where(moving[..., None], detail, 0)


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

    luminance_range = brightest - darkest
    moving = luminance_range >= 24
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

    baseline = np.where(supported[..., None], np.clip(persistent, -32, 32), 0)
    if np.mean(luminance_range >= 48) < 0.15:
        return baseline

    repeated = _estimate_repeated_detail(frames, moving, baseline)
    return baseline if repeated is None else repeated
