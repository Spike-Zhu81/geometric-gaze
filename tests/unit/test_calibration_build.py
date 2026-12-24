import pytest

from gaze_lab.calibration.build import build_profile
from gaze_lab.calibration.models import CalibrationSample, CalibrationTarget
from gaze_lab.contracts import EyeFeatures, FaceFeatures, Point2D


TARGET_VALUES = {
    CalibrationTarget.CENTER: (0.0, 0.0),
    CalibrationTarget.TOP_LEFT: (-1.0, -1.2),
    CalibrationTarget.TOP_RIGHT: (1.2, -1.0),
    CalibrationTarget.BOTTOM_LEFT: (-0.8, 1.0),
    CalibrationTarget.BOTTOM_RIGHT: (1.0, 1.2),
}


def sample(
    target: CalibrationTarget,
    x: float,
    y: float,
    *,
    yaw: float = 0.02,
    openness: float = 0.3,
) -> CalibrationSample:
    eye = EyeFeatures(x, y, iris_width_px=10.0, openness=openness)
    face = FaceFeatures(Point2D(0.5, 0.5), 0.4, 0.6, yaw)
    return CalibrationSample(target, eye, eye, face)


def complete_samples(*, count: int = 20) -> list[CalibrationSample]:
    return [
        sample(target, x, y)
        for target, (x, y) in TARGET_VALUES.items()
        for _ in range(count)
    ]


def test_build_profile_derives_edge_references_from_corner_targets() -> None:
    profile = build_profile(complete_samples())

    assert profile.base_left_iris_width == pytest.approx(10.0)
    assert profile.base_right_iris_width == pytest.approx(10.0)
    assert profile.base_yaw == pytest.approx(0.02)
    assert profile.mapping.center == Point2D(0.0, 0.0)
    assert profile.mapping.left == pytest.approx(-0.9)
    assert profile.mapping.right == pytest.approx(1.1)
    assert profile.mapping.top == pytest.approx(-1.1)
    assert profile.mapping.bottom == pytest.approx(1.1)


def test_build_profile_requires_all_five_targets() -> None:
    samples = [
        item
        for item in complete_samples()
        if item.target is not CalibrationTarget.BOTTOM_RIGHT
    ]

    with pytest.raises(ValueError, match="missing calibration target"):
        build_profile(samples)


def test_build_profile_requires_minimum_samples_per_target() -> None:
    with pytest.raises(ValueError, match="insufficient calibration samples"):
        build_profile(complete_samples(count=19))


def test_build_profile_rejects_unstable_target() -> None:
    samples = complete_samples()
    samples = [
        item
        for item in samples
        if item.target is not CalibrationTarget.TOP_LEFT
    ]
    samples.extend(
        sample(CalibrationTarget.TOP_LEFT, -1.2 if index % 2 else -0.8, -1.2)
        for index in range(20)
    )

    with pytest.raises(ValueError, match="unstable calibration target"):
        build_profile(samples)


def test_build_profile_rejects_head_pose_outside_gate() -> None:
    samples = complete_samples()
    samples = [
        item
        for item in samples
        if item.target is not CalibrationTarget.TOP_LEFT
    ]
    samples.extend(
        sample(CalibrationTarget.TOP_LEFT, -1.0, -1.2, yaw=0.21)
        for _ in range(20)
    )

    with pytest.raises(ValueError, match="pose_out_of_range"):
        build_profile(samples)


def test_build_profile_rejects_blink_samples() -> None:
    samples = [
        item
        for item in complete_samples()
        if item.target is not CalibrationTarget.CENTER
    ]
    samples.extend(
        sample(CalibrationTarget.CENTER, 0.0, 0.0, openness=0.1)
        for _ in range(20)
    )

    with pytest.raises(ValueError, match="calibration target"):
        build_profile(samples)


def test_build_profile_rejects_degenerate_mapping() -> None:
    samples = [
        sample(target, 0.0, 0.0)
        for target in CalibrationTarget
        for _ in range(20)
    ]

    with pytest.raises(ValueError, match="invalid calibration mapping.*left=.*right=.*top=.*bottom=.*required="):
        build_profile(samples)
