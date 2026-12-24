from dataclasses import dataclass
from enum import StrEnum

from gaze_lab.contracts import EyeFeatures, FaceFeatures, Point2D

ALGORITHM_VERSION = "eye-local-roll-v3"

class CalibrationTarget(StrEnum):
    CENTER = "center"
    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_RIGHT = "bottom_right"


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    target: CalibrationTarget
    left_eye: EyeFeatures
    right_eye: EyeFeatures
    face: FaceFeatures
    timestamp_ms: int | None = None
    frame_index: int | None = None


@dataclass(frozen=True, slots=True)
class MappingReferences:
    center: Point2D
    left: float
    right: float
    top: float
    bottom: float


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    schema_version: int
    base_left_iris_width: float
    base_right_iris_width: float
    base_yaw: float
    k_cancel_x: float
    mapping: MappingReferences
    participant_alias: str | None = None
    calibration_session_id: str | None = None
    screen_width_px: int | None = None
    screen_height_px: int | None = None
    algorithm_version: str = ALGORITHM_VERSION
