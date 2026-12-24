import random

from gaze_lab.contracts import Point2D
from gaze_lab.session.models import ScreenTarget, SessionKind


_CALIBRATION_POINTS = (
    ("center", Point2D(0.5, 0.5)),
    ("top_left", Point2D(0.0, 0.0)),
    ("top_right", Point2D(1.0, 0.0)),
    ("bottom_left", Point2D(0.0, 1.0)),
    ("bottom_right", Point2D(1.0, 1.0)),
)

_EVALUATION_POINTS = tuple(
    (
        "center" if vertical == horizontal == "center" else f"{vertical}_{horizontal}",
        Point2D(x, y),
    )
    for vertical, y in (("top", 0.0), ("center", 0.5), ("bottom", 1.0))
    for horizontal, x in (("left", 0.0), ("center", 0.5), ("right", 1.0))
)


def build_schedule(
    kind: SessionKind, *, repetitions: int, seed: int
) -> tuple[ScreenTarget, ...]:
    """Build a deterministic calibration or seeded evaluation target schedule."""
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")

    schedule: list[ScreenTarget] = []
    if kind is SessionKind.CALIBRATION:
        for repetition in range(repetitions):
            schedule.extend(
                ScreenTarget(name, point, repetition)
                for name, point in _CALIBRATION_POINTS
            )
        return tuple(schedule)

    generator = random.Random(seed)
    for repetition in range(repetitions):
        targets = [
            ScreenTarget(name, point, repetition)
            for name, point in _EVALUATION_POINTS
        ]
        generator.shuffle(targets)
        schedule.extend(targets)
    return tuple(schedule)
