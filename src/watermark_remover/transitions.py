from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .video import read_video_frame


def find_transition_pair(path: str | Path) -> tuple[int, int] | None:
    cap = cv2.VideoCapture(str(path))
    changes = deque(maxlen=3)
    candidates: list[tuple[float, int, np.ndarray]] = []
    strengths: list[float] = []
    previous = None
    index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (120, 68), interpolation=cv2.INTER_AREA).astype(np.float32)
            if previous is not None:
                changes.append(small - previous)
            previous = small

            if len(changes) == 3:
                jump = changes[1] - (changes[0] + changes[2]) * 0.5
                detail = jump - cv2.GaussianBlur(jump, (0, 0), sigmaX=2)
                strength = float(np.mean(np.abs(detail)))
                strengths.append(strength)
                candidates.append((strength, index - 1, detail))
                candidates.sort(key=lambda candidate: candidate[0], reverse=True)
                del candidates[12:]
            index += 1
    finally:
        cap.release()

    if len(strengths) < 12:
        return None

    floor = max(2.0, float(np.median(strengths)) * 1.5)
    for strength, start, opening in candidates:
        if strength < floor:
            break
        for other_strength, end, closing in candidates:
            if other_strength < floor:
                break
            if end - start < 8:
                continue
            norm = np.linalg.norm(opening) * np.linalg.norm(closing)
            if norm and np.sum(opening * closing) / norm <= -0.22:
                return start, end
    return None


def _terminal_boundary(scores: list[float]) -> int:
    window = 3
    if len(scores) < 2 * window:
        return len(scores)

    reference = float(np.percentile(scores, 75))
    if reference <= 0:
        return len(scores)

    # A missing layer should leave a sustained, abrupt drop. Comparing only to
    # a clip-wide threshold would cut ordinary changes in background contrast.
    absent = reference * 0.60
    if max(scores[-window:]) >= absent:
        return len(scores)

    end = len(scores) - window
    while end > 0 and scores[end - 1] < absent:
        end -= 1
    if end < window:
        return len(scores)

    before = float(np.median(scores[end - window:end]))
    after = float(np.median(scores[end:end + window]))
    if before >= reference * 0.75 and after <= before * 0.55:
        return end
    return len(scores)


def find_persistent_frame_range(
    path: str | Path, correction: np.ndarray
) -> tuple[int, int] | None:
    height, width = correction.shape[:2]
    scale = min(1.0, 480 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))

    template = cv2.resize(correction, size, interpolation=cv2.INTER_AREA)
    template -= cv2.GaussianBlur(template, (0, 0), sigmaX=2)
    support = np.max(np.abs(template), axis=2) > 2
    template_values = template[support]
    energy = float(np.sum(template_values ** 2))
    if energy == 0:
        return None

    scores: list[float] = []
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32)
            detail = small - cv2.GaussianBlur(small, (0, 0), sigmaX=2)
            scores.append(float(np.sum(detail[support] * template_values) / energy))
    finally:
        cap.release()

    end = _terminal_boundary(scores)
    start = len(scores) - _terminal_boundary(scores[::-1])
    if start >= end or (start == 0 and end == len(scores)):
        return None
    return start, end


def estimate_transition_overlay(
    path: str | Path,
) -> tuple[int, int, np.ndarray, np.ndarray] | None:
    pair = find_transition_pair(path)
    if pair is None:
        return None
    start, end = pair

    # Extrapolate both sides to the same time halfway between the adjacent frames.
    def sides(index: int) -> tuple[np.ndarray, np.ndarray]:
        frames = [read_video_frame(path, i).astype(np.float32) for i in range(index - 2, index + 2)]
        before = 1.5 * frames[1] - 0.5 * frames[0]
        after = 1.5 * frames[2] - 0.5 * frames[3]
        return before, after

    before, opening = sides(start)
    closing, after = sides(end)
    # The static overlay contribution cancels when comparing the two transitions.
    background_change = before - after
    observed_change = opening - closing
    energy = np.sum(background_change ** 2, axis=2)
    lost_contrast = np.sum(background_change * (background_change - observed_change), axis=2)
    positive_contrast_loss = lost_contrast >= 0.05 * energy
    energy = cv2.blur(energy, (9, 9))
    opacity = cv2.blur(lost_contrast, (9, 9)) / np.maximum(energy, 1)
    reliable = positive_contrast_loss & (energy >= 400) & (opacity >= 0.10) & (opacity <= 0.75)
    if np.mean(reliable) < 0.02:
        return None

    typical_opacity = float(np.median(opacity[reliable]))
    reliable &= np.abs(opacity - typical_opacity) <= 0.12
    before_overlay = opening - (1 - typical_opacity) * before
    after_overlay = closing - (1 - typical_opacity) * after
    consistency = np.mean(np.abs(before_overlay - after_overlay), axis=2) <= 18
    reliable &= consistency
    if np.mean(reliable) < 0.02:
        return None

    opacity_map = np.where(reliable, typical_opacity, 0).astype(np.float32)[..., None]
    overlay = np.clip((before_overlay + after_overlay) * 0.5, 0, 255 * typical_opacity)
    return start, end, opacity_map, np.where(reliable[..., None], overlay, 0)
