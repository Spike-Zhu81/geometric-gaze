from collections.abc import Sequence
from math import hypot

from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import (
    EyeFeatures,
    FrameSize,
    FusedEyeSignal,
    Point2D,
    ValidityReason,
)
from gaze_lab.features.indices import IrisIndices
from gaze_lab.features.axes import eye_axis

__all__ = ["IrisIndices", "extract_eye_features", "fuse_eyes"]


def _pixel_distance(a: Point2D, b: Point2D, frame: FrameSize) -> float:
    return hypot((a.x - b.x) * frame.width, (a.y - b.y) * frame.height)


def extract_eye_features(
    landmarks: Sequence[Point2D],
    indices: IrisIndices,
    frame: FrameSize,
    config: AlgorithmConfig = AlgorithmConfig(),
) -> EyeFeatures:
    """Extract iris displacement in a roll-normalized local eye basis.

    Input landmarks must be unmirrored. Image-right iris motion corresponds
    to screen-left gaze for a user facing the camera; vertical keeps its sign.
    """
    try:
        iris_center = landmarks[indices.center]
        horizontal_a = landmarks[indices.horizontal_a]
        horizontal_b = landmarks[indices.horizontal_b]
        upper_lid = landmarks[indices.upper_lid]
        lower_lid = landmarks[indices.lower_lid]
        corner_a = landmarks[indices.eye_corner_a]
        corner_b = landmarks[indices.eye_corner_b]
    except IndexError:
        return EyeFeatures(0.0, 0.0, 0.0, 0.0, ValidityReason.MISSING_LANDMARKS)

    iris_width_px = _pixel_distance(horizontal_a, horizontal_b, frame)
    eye_width_px = _pixel_distance(corner_a, corner_b, frame)
    openness = (
        _pixel_distance(upper_lid, lower_lid, frame) / eye_width_px
        if eye_width_px > 0.0
        else 0.0
    )

    if iris_width_px < config.min_iris_width_px or eye_width_px <= 0.0:
        return EyeFeatures(
            0.0,
            0.0,
            iris_width_px,
            openness,
            ValidityReason.INVALID_GEOMETRY,
        )

    eye_center_x = (corner_a.x + corner_b.x) / 2.0
    eye_center_y = (corner_a.y + corner_b.y) / 2.0
    ux, uy = eye_axis(corner_a, corner_b, frame)
    dx = (iris_center.x - eye_center_x) * frame.width
    dy = (iris_center.y - eye_center_y) * frame.height
    normalized_x = -(dx * ux + dy * uy) / iris_width_px
    normalized_y = (-dx * uy + dy * ux) / iris_width_px

    return EyeFeatures(normalized_x, normalized_y, iris_width_px, openness)


def fuse_eyes(
    left: EyeFeatures,
    right: EyeFeatures,
    *,
    baseline_left_width_px: float,
    baseline_right_width_px: float,
) -> FusedEyeSignal:
    """Fuse two eye signals using relative iris width as confidence."""
    if (
        left.validity is not ValidityReason.VALID
        or right.validity is not ValidityReason.VALID
    ):
        raise ValueError("both eyes must be valid")
    if baseline_left_width_px <= 0.0 or baseline_right_width_px <= 0.0:
        raise ValueError("baseline iris widths must be positive")

    left_confidence = left.iris_width_px / baseline_left_width_px
    right_confidence = right.iris_width_px / baseline_right_width_px
    confidence_sum = left_confidence + right_confidence
    if confidence_sum <= 0.0:
        raise ValueError("current iris widths must contain a positive value")

    left_weight = left_confidence / confidence_sum
    right_weight = right_confidence / confidence_sum
    return FusedEyeSignal(
        x=left.normalized_x * left_weight + right.normalized_x * right_weight,
        y=left.normalized_y * left_weight + right.normalized_y * right_weight,
        left_weight=left_weight,
        right_weight=right_weight,
    )
