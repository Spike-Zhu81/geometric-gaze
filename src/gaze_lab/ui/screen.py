"""Full-screen gaze comparison in the same canvas coordinates as calibration."""

from dataclasses import dataclass
from math import degrees

import cv2
import numpy as np

from gaze_lab.contracts import FrameSize, GazePrediction, Point2D, ValidityReason
from gaze_lab.ui.overlay import format_performance_line


TARGETS = tuple(Point2D(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9))
TARGET_COLOR = (210, 100, 20)


@dataclass
class DemoState:
    target_index: int = 4
    preview: bool = True
    diagnostics: bool = True
    paused: bool = False

    def handle_key(self, key: int) -> str | None:
        if key in (27, ord('q'), ord('Q')):
            return 'quit'
        if key in (ord('r'), ord('R')):
            return 'recalibrate'
        if ord('1') <= key <= ord('9'):
            self.target_index = key - ord('1')
        elif key in (ord('p'), ord('P')):
            self.preview = not self.preview
        elif key in (ord('d'), ord('D')):
            self.diagnostics = not self.diagnostics
        elif key == ord(' '):
            self.paused = not self.paused
        return None


def render_screen(
    frame_bgr: np.ndarray,
    prediction: GazePrediction,
    screen_size: FrameSize,
    state: DemoState,
    *,
    live_fps: float,
    processing_fps: float,
    gaze_point: Point2D | None = None,
) -> np.ndarray:
    width, height = screen_size.width, screen_size.height
    if width <= 0 or height <= 0:
        raise ValueError("screen dimensions must be positive")
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)

    def label(text: str, x: int, y: int, color=(65, 65, 65)) -> None:
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)

    label('GAZE CHECK   Blue: fixation target   Red: predicted gaze', 16, 26)
    label('1-9: target   P: camera   D: details   Space: pause   Q/Esc: exit', 16, height - 14)

    if state.preview:
        camera_h, camera_w = frame_bgr.shape[:2]
        scale = min(width * 0.2 / camera_w, height * 0.22 / camera_h)
        pw, ph = max(1, int(camera_w * scale)), max(1, int(camera_h * scale))
        x, y = max(0, width - pw - 16), int(height * 0.2)
        preview = cv2.resize(cv2.flip(frame_bgr, 1), (pw, ph))
        canvas[y:y + ph, x:x + pw] = preview
        label('Camera preview', x, max(12, y - 8))

    for index, point in enumerate(TARGETS):
        pixel = (int(point.x * (width - 1)), int(point.y * (height - 1)))
        active = index == state.target_index
        color = TARGET_COLOR if active else (175, 175, 175)
        cv2.circle(canvas, pixel, 14 if active else 5, color, 2 if active else -1)
        if active:
            cv2.circle(canvas, pixel, 3, color, -1)
        label(str(index + 1), pixel[0] + 19, pixel[1] + 5, color)

    point = gaze_point if gaze_point is not None else prediction.smoothed_point
    valid = prediction.validity is ValidityReason.VALID
    if point is not None:
        pixel = (int(point.x * (width - 1)), int(point.y * (height - 1)))
        cv2.circle(canvas, pixel, 8, (0, 0, 255) if valid else (130, 130, 130), -1)
    status = 'PAUSED' if state.paused else prediction.validity.value
    label(f'Target {state.target_index + 1}   Status: {status}', 16, height - 38,
          (65, 65, 65) if valid else (30, 60, 180))

    if state.diagnostics:
        roll = '-' if prediction.roll_radians is None else f'{degrees(prediction.roll_radians):.1f} deg'
        lines = [
            format_performance_line(live_fps=live_fps, processing_fps=processing_fps,
                                    latency_ms=prediction.latency_ms),
            f'Head roll: {roll}',
            f'Yaw proxy delta: {prediction.yaw_delta}',
            'Visual check only; no independent accuracy score.',
        ]
        for i, text in enumerate(lines):
            label(text, 16, int(height * 0.2) + i * 22)
    return canvas
