"""Command-line entry for the standalone guided CAL protocol."""
import argparse
import sys
from pathlib import Path

from gaze_lab.capture.guided_run import run_guided
from gaze_lab.capture.loop import CaptureCancelled


def build_parser():
    parser = argparse.ArgumentParser(description="五点引导式标定（不录制 EVAL）")
    parser.add_argument("--participant",required=True)
    parser.add_argument("--session-id",required=True)
    parser.add_argument("--output",type=Path,default=Path("data/raw"))
    parser.add_argument("--model",type=Path,default=Path("models/face_landmarker.task"))
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--screen-width",type=int,default=1280)
    parser.add_argument("--screen-height",type=int,default=720)
    return parser


def run(args, **dependencies):
    try:
        outcome = run_guided(args,**dependencies)
    except (CaptureCancelled,KeyboardInterrupt):
        print(f"已取消，未发布标定：{args.output/args.participant/args.session_id}")
        return 130
    except Exception as exc:
        print(f"引导标定失败：{exc}；run：{args.output/args.participant/args.session_id}",file=sys.stderr)
        return 1
    if outcome["profile"] is None:
        detail = {"global_failure":"全局方向映射不合格","limit":"目标达到尝试上限",
                  "unattributed_failure":"无法归因到单个目标"}.get(outcome["reason"],outcome["reason"])
        print(f"标定未通过：{detail}。未发布 profile。请检查光线和姿态。run：{outcome['run']}")
        return 2
    print(f"标定通过。run：{outcome['run']}；profile：{outcome['profile']}")
    return 0


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return 0 if stop.code == 0 else 1
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
