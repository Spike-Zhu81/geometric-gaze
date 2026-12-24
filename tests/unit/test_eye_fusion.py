import pytest

from gaze_lab.contracts import EyeFeatures, ValidityReason
from gaze_lab.features.eyes import fuse_eyes


def test_fuse_eyes_averages_signals_when_confidences_are_equal() -> None:
    left = EyeFeatures(0.2, 0.1, iris_width_px=10.0, openness=0.2)
    right = EyeFeatures(0.4, -0.1, iris_width_px=12.0, openness=0.2)

    result = fuse_eyes(
        left,
        right,
        baseline_left_width_px=10.0,
        baseline_right_width_px=12.0,
    )

    assert result.left_weight == pytest.approx(0.5)
    assert result.right_weight == pytest.approx(0.5)
    assert result.x == pytest.approx(0.3)
    assert result.y == pytest.approx(0.0)


def test_fuse_eyes_favors_the_eye_closer_to_its_baseline_width() -> None:
    left = EyeFeatures(0.0, 0.0, iris_width_px=5.0, openness=0.2)
    right = EyeFeatures(0.9, 0.3, iris_width_px=10.0, openness=0.2)

    result = fuse_eyes(
        left,
        right,
        baseline_left_width_px=10.0,
        baseline_right_width_px=10.0,
    )

    assert result.left_weight == pytest.approx(1.0 / 3.0)
    assert result.right_weight == pytest.approx(2.0 / 3.0)
    assert result.x == pytest.approx(0.6)
    assert result.y == pytest.approx(0.2)


def test_fuse_eyes_rejects_nonpositive_baseline_width() -> None:
    eye = EyeFeatures(0.0, 0.0, iris_width_px=10.0, openness=0.2)

    with pytest.raises(ValueError, match="baseline iris widths"):
        fuse_eyes(
            eye,
            eye,
            baseline_left_width_px=0.0,
            baseline_right_width_px=10.0,
        )


def test_fuse_eyes_rejects_invalid_eye() -> None:
    valid = EyeFeatures(0.0, 0.0, iris_width_px=10.0, openness=0.2)
    invalid = EyeFeatures(
        0.0,
        0.0,
        iris_width_px=10.0,
        openness=0.2,
        validity=ValidityReason.INVALID_GEOMETRY,
    )

    with pytest.raises(ValueError, match="both eyes must be valid"):
        fuse_eyes(
            invalid,
            valid,
            baseline_left_width_px=10.0,
            baseline_right_width_px=10.0,
        )
