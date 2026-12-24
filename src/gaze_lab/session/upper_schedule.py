"""Seeded center/upper target order for the short diagnostic recording."""

from random import Random

from gaze_lab.contracts import Point2D
from gaze_lab.session.models import ScreenTarget


UPPER_PROTOCOL_ID = 'upper-center-v1'


def build_upper_schedule(*, seed: int) -> tuple[ScreenTarget, ...]:
    """Alternate center visits with three rotated blocks of upper targets."""
    center = Point2D(.5, .5)
    upper_targets = [
        ('top_left', Point2D(0., 0.)),
        ('top_center', Point2D(.5, 0.)),
        ('top_right', Point2D(1., 0.)),
    ]
    Random(seed).shuffle(upper_targets)

    targets = [ScreenTarget('center', center, 0)]
    center_visit = 0
    for block in range(3):
        for name, point in upper_targets[block:] + upper_targets[:block]:
            targets.append(ScreenTarget(name, point, block))
            center_visit += 1
            targets.append(ScreenTarget('center', center, center_visit))
    return tuple(targets)
