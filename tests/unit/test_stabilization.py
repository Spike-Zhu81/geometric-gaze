import pytest

from gaze_lab.contracts import EyeFeatures, Point2D
from gaze_lab.stabilization.blink import eyes_are_open
from gaze_lab.stabilization.ema import Ema2D


def test_invalid_frame_does_not_change_ema_state() -> None:
    ema = Ema2D(alpha=0.2)
    assert ema.update(Point2D(0.0, 0.0)) == Point2D(0.0, 0.0)

    ema.skip()

    assert ema.update(Point2D(1.0, 1.0)) == Point2D(0.2, 0.2)


def test_reset_makes_next_valid_point_the_new_origin() -> None:
    ema = Ema2D(alpha=0.2)
    ema.update(Point2D(0.0, 0.0))

    ema.reset()

    assert ema.update(Point2D(1.0, 1.0)) == Point2D(1.0, 1.0)


def test_ema_rejects_invalid_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        Ema2D(alpha=0.0)


def test_both_eyes_must_meet_openness_threshold() -> None:
    open_eye = EyeFeatures(0.0, 0.0, iris_width_px=10.0, openness=0.2)
    closed_eye = EyeFeatures(0.0, 0.0, iris_width_px=10.0, openness=0.1)

    assert eyes_are_open(open_eye, open_eye, threshold=0.15)
    assert not eyes_are_open(open_eye, closed_eye, threshold=0.15)
