from dataclasses import dataclass
from enum import StrEnum

from gaze_lab.contracts import Point2D


class SessionKind(StrEnum):
    CALIBRATION = "calibration"
    EVALUATION = "evaluation"


@dataclass(frozen=True, slots=True)
class ScreenTarget:
    name: str
    normalized: Point2D
    repetition: int


@dataclass(frozen=True, slots=True)
class SessionMetadata:
    schema_version: int
    participant_alias: str
    session_id: str
    kind: SessionKind
    created_at: str
    screen_width_px: int
    screen_height_px: int
    random_seed: int
