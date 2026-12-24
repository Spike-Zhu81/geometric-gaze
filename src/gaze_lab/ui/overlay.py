import cv2
import numpy as np

from gaze_lab.contracts import GazePrediction, Point2D


def display_point(point: Point2D, *, mirrored: bool) -> Point2D:
    """Transform only display coordinates; algorithm coordinates stay immutable."""
    return Point2D(1.0 - point.x, point.y) if mirrored else point


def _format_point(label: str, point: Point2D | None) -> str:
    if point is None:
        return f"{label}: -"
    return f"{label}: ({point.x:.3f}, {point.y:.3f})"


def format_performance_line(
    *, live_fps: float, processing_fps: float, latency_ms: float
) -> str:
    return (
        f"live fps: {live_fps:.1f}  processing fps: {processing_fps:.1f}  "
        f"latency: {latency_ms:.2f} ms"
    )


def render_overlay(
    frame_bgr: np.ndarray,
    prediction: GazePrediction,
    *,
    live_fps: float,
    processing_fps: float,
    mirrored: bool = True,
    diagnostics: bool = True,
    gaze_point: Point2D | None = None,
) -> np.ndarray:
    canvas = cv2.flip(frame_bgr, 1) if mirrored else frame_bgr.copy()
    point = gaze_point if gaze_point is not None else prediction.smoothed_point
    if point is not None:
        # Gaze is already mapped to screen coordinates. Only the camera
        # background is mirrored, otherwise screen-left would render right.
        shown = point
        pixel = (
            int(shown.x * max(canvas.shape[1] - 1, 1)),
            int(shown.y * max(canvas.shape[0] - 1, 1)),
        )
        cv2.circle(canvas, pixel, 10, (0, 0, 255), thickness=-1)

    if diagnostics:
        lines = [
            f"validity: {prediction.validity.value}",
            format_performance_line(
                live_fps=live_fps,
                processing_fps=processing_fps,
                latency_ms=prediction.latency_ms,
            ),
            f"weights: {prediction.left_weight} / {prediction.right_weight}",
            f"yaw delta: {prediction.yaw_delta}",
            _format_point("raw", prediction.raw_signal),
            _format_point("corrected", prediction.corrected_signal),
            _format_point("mapped", prediction.screen_point),
        ]
        for index, line in enumerate(lines):
            cv2.putText(
                canvas,
                line,
                (12, 24 + index * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (40, 255, 40),
                1,
                cv2.LINE_AA,
            )
    return canvas
