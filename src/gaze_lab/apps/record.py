import argparse
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from gaze_lab.capture.camera import Camera
from gaze_lab.capture.loop import CaptureCancelled, capture_for
from gaze_lab.contracts import FrameSize
from gaze_lab.session.io import SessionWriter
from gaze_lab.session.models import SessionKind, SessionMetadata
from gaze_lab.session.targets import build_schedule


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="录制视线标定或评估会话")
    parser.add_argument("--participant", required=True)
    parser.add_argument("--kind", required=True, choices=[kind.value for kind in SessionKind])
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--screen-width", type=int, default=1280)
    parser.add_argument("--screen-height", type=int, default=720)
    parser.add_argument("--settle-ms", type=int, default=500)
    parser.add_argument("--target-ms", type=int, default=1500)
    return parser


def _target_canvas(width: int, height: int, x: float, y: float) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    pixel = (int(x * (width - 1)), int(y * (height - 1)))
    cv2.circle(canvas, pixel, 14, (30, 30, 220), thickness=-1)
    return canvas


def run(args: argparse.Namespace) -> int:
    if args.screen_width <= 0 or args.screen_height <= 0:
        raise ValueError("screen dimensions must be positive")
    if args.settle_ms < 0 or args.target_ms <= 0:
        raise ValueError("settle duration must be nonnegative and target duration positive")
    kind = SessionKind(args.kind)
    repetitions = 1 if kind is SessionKind.CALIBRATION else 3
    schedule = build_schedule(kind, repetitions=repetitions, seed=args.seed)
    metadata = SessionMetadata(
        schema_version=1,
        participant_alias=args.participant,
        session_id=args.session_id,
        kind=kind,
        created_at=datetime.now().astimezone().isoformat(),
        screen_width_px=args.screen_width,
        screen_height_px=args.screen_height,
        random_seed=args.seed,
    )

    window = "gaze-record"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        with Camera(args.camera) as camera:
            with SessionWriter(
                args.output,
                metadata,
                frame_size=FrameSize(camera.width, camera.height),
                fps=camera.fps,
            ) as writer:
                for target in schedule:
                    canvas = _target_canvas(
                        args.screen_width,
                        args.screen_height,
                        target.normalized.x,
                        target.normalized.y,
                    )
                    cv2.imshow(window, canvas)
                    capture_for(camera, args.settle_ms,
                                lambda timestamp, frame: cv2.imshow(window, canvas),
                                clock=monotonic)

                    def save(timestamp_ms, frame):
                        writer.append_observation(
                            timestamp_ms=timestamp_ms,
                            target=target,
                            frame_bgr=frame,
                        )
                        cv2.imshow(window, canvas)
                    capture_for(camera, args.target_ms, save, clock=monotonic)
    except CaptureCancelled:
        return 0
    finally:
        cv2.destroyWindow(window)
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))
