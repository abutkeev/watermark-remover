from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detection import (
    candidate_from_full_frame_mask,
    detect_repeated_overlay_candidates,
    detect_static_overlay_candidates,
)
from .estimation import (
    estimate_overlay_model,
    estimate_repeated_overlay_models,
)
from .known_profiles import detect_known_tiled_profile
from .models import OverlayModel, Rect
from .removal import estimate_persistent_detail, remove_overlay_from_frame
from .transitions import estimate_transition_overlay, find_persistent_frame_range
from .video import encode_processed_video, read_video_frame, sample_video_frames, video_metadata


class NoOverlayError(RuntimeError):
    pass


@dataclass
class AnalysisResult:
    models: list[OverlayModel]
    report: dict[str, Any]

    @property
    def model(self) -> OverlayModel:
        """Backward-compatible access to the first selected model."""
        if not self.models:
            raise RuntimeError("analysis contains no overlay model")
        return self.models[0]


class WatermarkRemover:
    def __init__(
        self,
        *,
        sample_count: int = 18,
        min_confidence: float = 0.55,
        max_candidates: int = 12,
    ) -> None:
        self.sample_count = sample_count
        self.min_confidence = min_confidence
        self.max_candidates = max_candidates

    def analyze(
        self,
        input_path: str | Path,
        *,
        mask_path: str | Path | None = None,
        debug_dir: str | Path | None = None,
    ) -> AnalysisResult:
        frames = sample_video_frames(input_path, self.sample_count)
        frame_height, frame_width = frames[0].shape[:2]

        known_profile_report: dict[str, Any] | None = None

        if mask_path is not None:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"cannot read mask: {mask_path}")
            candidates = [
                candidate_from_full_frame_mask(
                    mask,
                    (frame_height, frame_width),
                )
            ]
            candidate_models = [
                estimate_overlay_model(frames, candidates[0])
            ]
            models = candidate_models
            selection_mode = "manual"
            candidate_count = len(candidates)
        else:
            # Fast path: a calibrated alpha profile is more reliable than trying
            # to rediscover alpha from a short/static clip. Matching is still
            # visual/provider-agnostic at runtime: the profile is only applied
            # when its alpha shape and repetition lattice both correlate strongly.
            known_match = detect_known_tiled_profile(frames[0])

            if known_match is not None:
                models = known_match.to_models()
                candidate_models = models
                selection_mode = "known-profile"
                candidate_count = len(models)
                known_profile_report = {
                    "profile_id": known_match.profile_id,
                    "aggregate_score": known_match.aggregate_score,
                    "median_tile_score": float(
                        np.median(known_match.tile_scores)
                    ),
                    "tile_scores": known_match.tile_scores,
                    "step_x": known_match.step_x,
                    "step_y": known_match.step_y,
                    "profile_scale": known_match.scale,
                    "confidence": known_match.confidence,
                }
            else:
                repeated = detect_repeated_overlay_candidates(
                    frames,
                    max_candidates=max(self.max_candidates, 16),
                )
                if len(repeated) >= 3:
                    candidates = repeated
                    selection_mode = "spatial-repeat"
                else:
                    candidates = detect_static_overlay_candidates(
                        frames,
                        max_candidates=self.max_candidates,
                    )
                    selection_mode = "temporal-best"

                if not candidates:
                    raise NoOverlayError(
                        "no overlay candidate found; provide --mask for a manual region"
                    )

                if selection_mode == "spatial-repeat":
                    candidate_models = estimate_repeated_overlay_models(
                        frames,
                        candidates,
                    )
                    models = candidate_models
                else:
                    candidate_models = [
                        estimate_overlay_model(frames, candidate)
                        for candidate in candidates
                    ]
                    candidate_models.sort(
                        key=lambda item: item.confidence,
                        reverse=True,
                    )
                    models = [candidate_models[0]]

                candidate_count = len(candidates)

        report: dict[str, Any] = {
            "input": str(input_path),
            "frame": {
                "width": frame_width,
                "height": frame_height,
            },
            "sample_count": len(frames),
            "selection_mode": selection_mode,
            "candidate_count": candidate_count,
            "selected_count": len(models),
            "selected": [model.report() for model in models],
            "candidates": [model.report() for model in candidate_models],
            "safety_policy": "keep-original-on-uncertainty",
        }

        if known_profile_report is not None:
            report["known_profile"] = known_profile_report

        if debug_dir is not None:
            self._write_debug_files(models, Path(debug_dir))
            report["debug_dir"] = str(debug_dir)

        return AnalysisResult(models=models, report=report)

    @staticmethod
    def _reference_overlay(
        input_path: str | Path,
        opacity: float,
        overlay_path: str | Path | None,
        black_frame: int | None,
    ) -> AnalysisResult:
        width, height, _, _ = video_metadata(input_path)
        if black_frame is not None:
            frame = read_video_frame(input_path, black_frame)
            colors = np.clip(frame.astype(np.float32) / (255.0 * opacity), 0.0, 1.0)
            source = {"black_frame": black_frame}
            selection_mode = "black-frame-overlay"
        else:
            image = cv2.imread(str(overlay_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot read overlay: {overlay_path}")
            colors = image.astype(np.float32) / 255.0
            source = {"overlay": str(overlay_path)}
            selection_mode = "reference-overlay"

        if colors.shape != (height, width, 3):
            raise ValueError(f"overlay must match video dimensions ({width}x{height})")

        model = OverlayModel(
            rect=Rect(0, 0, width, height),
            mask=np.ones((height, width), dtype=bool),
            alpha=np.full((height, width), opacity, dtype=np.float32),
            rgb=colors,
            fit_error=np.zeros((height, width), dtype=np.float32),
            confidence=1.0,
            method="reverse-alpha-reference",
        )
        return AnalysisResult(
            models=[model],
            report={
                "input": str(input_path),
                "frame": {"width": width, "height": height},
                "selection_mode": selection_mode,
                **source,
                "opacity": opacity,
                "selected_count": 1,
                "selected": [model.report()],
            },
        )

    def remove(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        analysis: AnalysisResult | None = None,
        mask_path: str | Path | None = None,
        debug_dir: str | Path | None = None,
        crf: int = 18,
        preset: str = "medium",
        fallback_mode: str = "keep",
        overlay_path: str | Path | None = None,
        overlay_opacity: float | None = None,
        black_frame: int | None = None,
        estimate_overlay: bool = True,
    ) -> AnalysisResult:
        estimated_detail = None
        transition_overlay = None
        frame_range = None
        estimate_attempted = False
        has_reference = overlay_path is not None or black_frame is not None
        if has_reference:
            if overlay_path is not None and black_frame is not None:
                raise ValueError("choose either an overlay image or a black frame")
            if mask_path is not None or analysis is not None:
                raise ValueError("overlay cannot be combined with a mask or supplied analysis")
            if overlay_opacity is None or not 0.02 <= overlay_opacity <= 0.88:
                raise ValueError("overlay opacity must be between 0.02 and 0.88")
            analysis = self._reference_overlay(input_path, overlay_opacity, overlay_path, black_frame)
            if debug_dir is not None:
                self._write_debug_files(analysis.models, Path(debug_dir))
                analysis.report["debug_dir"] = str(debug_dir)
        elif overlay_opacity is not None:
            raise ValueError("opacity requires an overlay image or a black frame")
        elif analysis is None:
            estimate_attempted = estimate_overlay and mask_path is None
            if estimate_attempted:
                frames = sample_video_frames(input_path, self.sample_count)
                if len(frames) >= 8:
                    estimated_detail = estimate_persistent_detail(frames)
                height, width = frames[0].shape[:2]
                del frames
                if estimated_detail is not None:
                    frame_range = find_persistent_frame_range(input_path, estimated_detail)
                else:
                    transition_overlay = estimate_transition_overlay(input_path)
                    if transition_overlay is not None:
                        frame_range = transition_overlay[:2]

            if estimated_detail is not None or transition_overlay is not None:
                analysis = AnalysisResult(
                    models=[],
                    report={
                        "input": str(input_path),
                        "frame": {"width": width, "height": height},
                        "selection_mode": (
                            "transition-overlay" if transition_overlay is not None
                            else "persistent-detail"
                        ),
                        "selected_count": 0,
                        "selected": [],
                    },
                )
            else:
                try:
                    analysis = self.analyze(
                        input_path,
                        mask_path=mask_path,
                        debug_dir=debug_dir,
                    )
                except NoOverlayError:
                    if not estimate_attempted:
                        raise
                    analysis = AnalysisResult(
                        models=[],
                        report={
                            "input": str(input_path),
                            "frame": {"width": width, "height": height},
                            "selection_mode": "keep-original",
                            "selected_count": 0,
                            "selected": [],
                        },
                    )

        if estimate_attempted:
            analysis.report["full_frame_estimate"] = (
                "applied" if estimated_detail is not None or transition_overlay is not None else "skipped"
            )
        if frame_range is not None:
            analysis.report["frame_range"] = {"start": frame_range[0], "end": frame_range[1]}

        if transition_overlay is not None or estimated_detail is not None:
            if transition_overlay is not None:
                support = transition_overlay[2][..., 0] > 0
            else:
                support = np.any(estimated_detail != 0, axis=2)
            ys, xs = np.nonzero(support)
            analysis.report["correction_region"] = Rect(
                int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
            ).to_dict()

        deblend_flags = [
            (has_reference or model.confidence >= self.min_confidence)
            and bool(np.any(model.mask))
            for model in analysis.models
        ]

        def process(frame: np.ndarray) -> np.ndarray:
            if transition_overlay is not None:
                _, _, opacity, overlay = transition_overlay
                clean = (frame.astype(np.float32) - overlay) / (1 - opacity)
                return np.rint(np.clip(clean, 0, 255)).astype(np.uint8)

            if estimated_detail is not None:
                clean = frame.astype(np.float32) - estimated_detail
                return np.rint(np.clip(clean, 0, 255)).astype(np.uint8)

            output = frame
            for model, allow_deblend in zip(
                analysis.models,
                deblend_flags,
                strict=True,
            ):
                output = remove_overlay_from_frame(
                    output,
                    model,
                    allow_deblend=allow_deblend,
                    fallback_mode=fallback_mode,
                )
            return output

        encode_processed_video(
            input_path,
            output_path,
            process,
            crf=crf,
            preset=preset,
            frame_range=frame_range,
        )

        analysis.report["output"] = str(output_path)
        analysis.report["fallback_mode"] = fallback_mode
        analysis.report["deblend_enabled"] = deblend_flags
        analysis.report["deblend_model_count"] = int(sum(deblend_flags))
        analysis.report["deblend_disabled_model_count"] = int(
            len(deblend_flags) - sum(deblend_flags)
        )
        return analysis

    @staticmethod
    def save_report(
        report: dict[str, Any],
        path: str | Path,
    ) -> None:
        Path(path).write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _write_debug_files(
        models: list[OverlayModel],
        directory: Path,
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)

        for index, model in enumerate(models):
            model_dir = directory / f"model-{index:02d}"
            model_dir.mkdir(parents=True, exist_ok=True)

            cv2.imwrite(
                str(model_dir / "mask.png"),
                model.mask.astype(np.uint8) * 255,
            )
            cv2.imwrite(
                str(model_dir / "alpha.png"),
                np.clip(model.alpha * 255.0, 0, 255).astype(np.uint8),
            )
            cv2.imwrite(
                str(model_dir / "overlay-rgb.png"),
                np.clip(model.rgb * 255.0, 0, 255).astype(np.uint8),
            )
            error_preview = np.clip(
                model.fit_error / 0.08 * 255.0,
                0,
                255,
            ).astype(np.uint8)
            cv2.imwrite(
                str(model_dir / "fit-error.png"),
                error_preview,
            )
