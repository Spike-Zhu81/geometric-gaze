import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic, perf_counter

import cv2

from gaze_lab.calibration.io import load_profile
from gaze_lab.capture.camera import Camera
from gaze_lab.contracts import FrameSize, Point2D, ValidityReason
from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider
from gaze_lab.pipeline import GazePipeline
from gaze_lab.ui.screen import DemoState, render_screen


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行实时视线估计演示")
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=int)
    return parser


def run(args: argparse.Namespace) -> int:
    profile = load_profile(args.profile)
    if profile.screen_width_px is None or profile.screen_height_px is None:
        raise ValueError("calibration screen size is missing; recalibrate with gaze-calibrate")
    screen_size = FrameSize(profile.screen_width_px, profile.screen_height_px)
    provider = MediaPipeLandmarkProvider(args.model)
    pipeline = GazePipeline()
    state = DemoState()
    last_valid_point: Point2D | None = None
    invalid_since: float | None = None
    live_fps = 0.0
    processing_fps = 0.0
    window = "gaze-demo"

    try:
        # Match the recording window mode and canvas aspect ratio exactly.
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        with Camera(args.camera) as camera:
            while True:
                loop_started = perf_counter()
                if not state.paused:
                    timestamp_ms, frame = camera.read()
                    processing_started = perf_counter()
                    points = provider.detect(frame, timestamp_ms)
                    prediction = pipeline.predict(
                        points,
                        FrameSize(camera.width, camera.height),
                        timestamp_ms=timestamp_ms,
                        profile=profile,
                    )
                    latency_ms = (perf_counter() - processing_started) * 1000.0
                    prediction = replace(prediction, latency_ms=latency_ms)
                    processing_fps = 1000.0 / latency_ms if latency_ms > 0.0 else 0.0

                if (
                    prediction.validity is ValidityReason.VALID
                    and prediction.smoothed_point is not None
                ):
                    last_valid_point = prediction.smoothed_point
                    invalid_since = None
                elif invalid_since is None:
                    invalid_since = monotonic()
                shown_point = last_valid_point
                if invalid_since is not None and monotonic() - invalid_since >= 0.5:
                    shown_point = None

                canvas = render_screen(
                    frame, prediction, screen_size, state,
                    live_fps=live_fps,
                    processing_fps=processing_fps,
                    gaze_point=shown_point,
                )
                cv2.imshow(window, canvas)
                key = cv2.waitKey(30 if state.paused else 1) & 0xFF
                was_paused = state.paused
                action = state.handle_key(key)
                if was_paused and not state.paused:
                    pipeline.reset()
                if action == 'quit':
                    break
                if action == 'recalibrate':
                    print("请重新运行 gaze-record 与 gaze-calibrate 完成标定。")
                    break
                loop_elapsed = perf_counter() - loop_started
                if not state.paused:
                    live_fps = 1.0 / loop_elapsed if loop_elapsed > 0.0 else 0.0
    finally:
        provider.close()
        cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))
