from __future__ import annotations

import argparse
import json
import sys

from .engine import WatermarkRemover


def _common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print the full JSON report")
    parser.add_argument("--sample-count", type=int, default=18)
    parser.add_argument("--min-confidence", type=float, default=0.55)
    parser.add_argument("--debug-dir")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="watermark-remover",
        description="Provider-agnostic transparent video overlay remover",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="detect and estimate an overlay")
    analyze.add_argument("input")
    analyze.add_argument("--report")
    analyze.add_argument("--mask", help="full-frame grayscale watermark mask")
    _common_options(analyze)

    remove = subparsers.add_parser("remove", help="remove an overlay from a video")
    remove.add_argument("input")
    remove.add_argument("output")
    remove.add_argument("--report")
    remove.add_argument("--crf", type=int, default=18)
    remove.add_argument("--preset", default="medium")
    remove.add_argument(
        "--fallback",
        choices=("keep", "inpaint"),
        default="keep",
        help=(
            "handling for uncertain pixels; 'keep' is the safe default, "
            "'inpaint' is destructive and must be explicitly requested"
        ),
    )
    source = remove.add_mutually_exclusive_group()
    source.add_argument("--mask", help="full-frame grayscale watermark mask")
    source.add_argument("--overlay", help="original full-frame overlay image")
    source.add_argument("--black-frame", type=int, help="zero-based frame with a black background under the overlay")
    remove.add_argument(
        "--estimate-overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="estimate persistent full-frame details with a moving background (default: enabled)",
    )
    remove.add_argument("--opacity", type=float, help="known overlay opacity (0.02 to 0.88)")
    _common_options(remove)

    return parser


def print_summary(report: dict, command: str) -> None:
    print(f"Input: {report['input']}")
    frame = report["frame"]
    print(f"Frame size: {frame['width']} × {frame['height']}")
    print(f"Mode: {report['selection_mode']}")
    if command == "remove":
        print(f"Output: {report['output']}")
        estimate = report.get("full_frame_estimate")
        if "frame_range" in report:
            interval = report["frame_range"]
            print(f"Corrected frames: {interval['start']}–{interval['end'] - 1}")
        elif estimate == "applied":
            print("Automatic correction: reduced persistent detail")
        else:
            print(f"Overlays corrected: {report['deblend_model_count']}")
            if estimate == "skipped":
                print("Full-frame correction: skipped")
    else:
        print(f"Candidates: {report['candidate_count']}")
        for index, model in enumerate(report["selected"], start=1):
            print(f"Overlay {index}: {model['method']} (confidence {model['confidence']:.0%})")


def main() -> None:
    args = build_parser().parse_args()
    engine = WatermarkRemover(
        sample_count=args.sample_count,
        min_confidence=args.min_confidence,
    )

    try:
        if args.command == "analyze":
            result = engine.analyze(
                args.input,
                mask_path=args.mask,
                debug_dir=args.debug_dir,
            )
        else:
            result = engine.remove(
                args.input,
                args.output,
                mask_path=args.mask,
                debug_dir=args.debug_dir,
                crf=args.crf,
                preset=args.preset,
                fallback_mode=args.fallback,
                overlay_path=args.overlay,
                overlay_opacity=args.opacity,
                black_frame=args.black_frame,
                estimate_overlay=args.estimate_overlay,
            )

        if args.report:
            engine.save_report(result.report, args.report)
        if args.json:
            print(json.dumps(result.report, indent=2))
        else:
            print_summary(result.report, args.command)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
