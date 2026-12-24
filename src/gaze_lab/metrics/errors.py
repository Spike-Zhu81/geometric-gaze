from math import atan2, degrees, hypot

from gaze_lab.contracts import Point2D


def _scaled_error(
    predicted: Point2D, target: Point2D, width: float, height: float
) -> float:
    return hypot(
        (predicted.x - target.x) * width,
        (predicted.y - target.y) * height,
    )


def pixel_error(
    predicted: Point2D,
    target: Point2D,
    *,
    width_px: int,
    height_px: int,
) -> float:
    if width_px <= 0 or height_px <= 0:
        raise ValueError("screen pixel dimensions must be positive")
    return _scaled_error(predicted, target, float(width_px), float(height_px))


def physical_error_cm(
    predicted: Point2D,
    target: Point2D,
    *,
    width_cm: float | None,
    height_cm: float | None,
) -> float | None:
    if (
        width_cm is None
        or height_cm is None
        or width_cm <= 0.0
        or height_cm <= 0.0
    ):
        return None
    return _scaled_error(predicted, target, width_cm, height_cm)


def angular_error_deg(
    error_cm: float | None, *, viewing_distance_cm: float | None
) -> float | None:
    if (
        error_cm is None
        or viewing_distance_cm is None
        or viewing_distance_cm <= 0.0
    ):
        return None
    return degrees(atan2(error_cm, viewing_distance_cm))
