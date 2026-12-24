"""Recording-condition hints; deliberately separate from gaze validity."""
from dataclasses import dataclass, fields
from math import isfinite
from statistics import median

from gaze_lab.contracts import FrameSize
from gaze_lab.features.face import extract_face_features
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS


@dataclass(frozen=True)
class Position:
    eye_x: float
    eye_y: float
    width: float
    height: float

    def __post_init__(self):
        if not all(isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError('nonfinite position')
        if self.width <= 0 or self.height <= 0:
            raise ValueError('nonpositive face size')


def position_from_landmarks(points, frame_size: FrameSize) -> Position | None:
    if points is None or len(points) != 478:
        return None
    try:
        face = extract_face_features(points, nose_index=1, frame_size=frame_size)
        corners = [points[index] for eye in (LEFT_IRIS, RIGHT_IRIS)
                   for index in (eye.eye_corner_a, eye.eye_corner_b)]
        return Position(sum(p.x for p in corners)/4, sum(p.y for p in corners)/4,
                        face.face_width, face.face_height)
    except (IndexError, ValueError):
        return None


def median_position(samples: list[Position]) -> Position:
    if not samples:
        raise ValueError('no baseline samples')
    return Position(*(median(getattr(p, f.name) for p in samples) for f in fields(Position)))


class ConsistencyMonitor:
    """Fixed reference and 500ms debounce, never filters or pauses capture."""
    POSITION_LIMIT = .02
    SCALE_LIMIT = .03
    CONFIRM_MS = 500

    def __init__(self, baseline: Position):
        self.baseline = baseline
        self._confirmed: bool | None = None
        self._pending: bool | None = None
        self._since = 0

    def update(self, position: Position | None, timestamp_ms: int) -> dict:
        if position is None:
            self._confirmed = self._pending = None
            return dict(state='unknown', dx=None, dy=None, width_change=None, height_change=None)
        b = self.baseline
        delta = dict(dx=position.eye_x-b.eye_x, dy=position.eye_y-b.eye_y,
                     width_change=position.width/b.width-1, height_change=position.height/b.height-1)
        outside = (max(abs(delta['dx']), abs(delta['dy'])) > self.POSITION_LIMIT
                   or max(abs(delta['width_change']), abs(delta['height_change'])) > self.SCALE_LIMIT)
        if self._pending is None or outside != self._pending:
            self._pending, self._since = outside, timestamp_ms
        if timestamp_ms-self._since >= self.CONFIRM_MS:
            self._confirmed = outside
        state = 'checking' if self._confirmed is None else ('move_back' if self._confirmed else 'ok')
        return dict(state=state, **delta)
