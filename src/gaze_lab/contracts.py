from dataclasses import dataclass
from enum import StrEnum


class ValidityReason(StrEnum):
    VALID = "valid"
    NO_FACE = "no_face"
    MISSING_LANDMARKS = "missing_landmarks"
    INVALID_GEOMETRY = "invalid_geometry"
    BLINK = "blink"
    POSE_OUT_OF_RANGE = "pose_out_of_range"
    MAPPING_OUT_OF_RANGE = "mapping_out_of_range"


@dataclass(frozen=True, slots=True)
class Point2D:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class FrameSize:
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class EyeFeatures:
    normalized_x: float
    normalized_y: float
    iris_width_px: float
    openness: float
    validity: ValidityReason = ValidityReason.VALID


@dataclass(frozen=True, slots=True)
class FusedEyeSignal:
    x: float
    y: float
    left_weight: float
    right_weight: float


@dataclass(frozen=True, slots=True)
class FaceFeatures:
    centroid: Point2D
    face_width: float
    face_height: float
    current_yaw: float
    roll_radians: float = 0.0


@dataclass(frozen=True, slots=True)
class GazePrediction:
    timestamp_ms: int
    raw_signal: Point2D | None
    corrected_signal: Point2D | None
    screen_point: Point2D | None
    smoothed_point: Point2D | None
    latency_ms: float
    left_weight: float | None
    right_weight: float | None
    yaw_delta: float | None
    validity: ValidityReason
    roll_radians: float | None = None
