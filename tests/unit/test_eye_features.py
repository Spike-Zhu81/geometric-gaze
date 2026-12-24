import pytest

from gaze_lab.contracts import FrameSize, Point2D, ValidityReason
from gaze_lab.features.eyes import IrisIndices, extract_eye_features


INDICES = IrisIndices(
    center=0,
    horizontal_a=1,
    horizontal_b=2,
    vertical_a=3,
    vertical_b=4,
    upper_lid=5,
    lower_lid=6,
    eye_corner_a=7,
    eye_corner_b=8,
)


def test_extract_eye_features_uses_iris_width_for_scale() -> None:
    landmarks = (
        Point2D(0.55, 0.50),
        Point2D(0.40, 0.50),
        Point2D(0.60, 0.50),
        Point2D(0.50, 0.45),
        Point2D(0.50, 0.55),
        Point2D(0.50, 0.47),
        Point2D(0.50, 0.53),
        Point2D(0.30, 0.50),
        Point2D(0.70, 0.50),
    )

    result = extract_eye_features(landmarks, INDICES, FrameSize(1000, 500))

    assert result.validity is ValidityReason.VALID
    assert result.iris_width_px == pytest.approx(200.0)
    assert result.normalized_x == pytest.approx(-0.25)
    assert result.normalized_y == pytest.approx(0.0)
    assert result.openness == pytest.approx(0.075)


def test_vertical_signal_uses_eye_corner_reference() -> None:
    landmarks = (
        Point2D(0.50, 0.52),
        Point2D(0.40, 0.40),
        Point2D(0.60, 0.40),
        Point2D(0.50, 0.45),
        Point2D(0.50, 0.55),
        Point2D(0.50, 0.47),
        Point2D(0.50, 0.53),
        Point2D(0.30, 0.50),
        Point2D(0.70, 0.50),
    )

    result = extract_eye_features(landmarks, INDICES, FrameSize(1000, 500))

    assert result.normalized_y == pytest.approx(0.05)


def moving_iris(dx: float, dy: float) -> tuple[Point2D, ...]:
    """The iris moves as a whole inside stationary eye corners."""
    return (
        Point2D(0.5 + dx, 0.5 + dy),
        Point2D(0.48 + dx, 0.5 + dy),
        Point2D(0.52 + dx, 0.5 + dy),
        Point2D(0.5 + dx, 0.48 + dy),
        Point2D(0.5 + dx, 0.52 + dy),
        Point2D(0.5, 0.46), Point2D(0.5, 0.54),
        Point2D(0.4, 0.5), Point2D(0.6, 0.5),
    )


@pytest.mark.parametrize("dx,dy,x,y", [
    (0.02, 0.0, -0.5, 0.0), (-0.02, 0.0, 0.5, 0.0),
    (0.0, 0.02, 0.0, 0.25), (0.0, -0.02, 0.0, -0.25),
])
def test_whole_iris_motion_survives_in_screen_direction(dx, dy, x, y):
    eye = extract_eye_features(moving_iris(dx, dy), INDICES, FrameSize(1000, 500))
    assert eye.normalized_x == pytest.approx(x)
    assert eye.normalized_y == pytest.approx(y)


def test_eye_reference_is_translation_and_uniform_scale_invariant():
    points = moving_iris(0.02, -0.02)
    transformed = tuple(Point2D(p.x * 0.5 + 0.1, p.y * 0.5 + 0.2) for p in points)
    a = extract_eye_features(points, INDICES, FrameSize(1000, 500))
    b = extract_eye_features(transformed, INDICES, FrameSize(1000, 500))
    assert b.normalized_x == pytest.approx(a.normalized_x)
    assert b.normalized_y == pytest.approx(a.normalized_y)


def test_moving_iris_can_build_five_point_mapping():
    from gaze_lab.calibration.build import build_profile
    from gaze_lab.calibration.models import CalibrationSample, CalibrationTarget
    from gaze_lab.contracts import FaceFeatures
    from gaze_lab.mapping.piecewise import map_to_screen

    targets = [("center", 0, 0), ("top_left", 0.02, -0.02),
               ("top_right", -0.02, -0.02), ("bottom_left", 0.02, 0.02),
               ("bottom_right", -0.02, 0.02)]
    samples = []
    for name, dx, dy in targets:
        eye = extract_eye_features(moving_iris(dx, dy), INDICES, FrameSize(1000, 500))
        samples.extend([CalibrationSample(CalibrationTarget(name), eye, eye,
                       FaceFeatures(Point2D(0.5, 0.5), 0.6, 0.6, 0.0))] * 20)
    profile = build_profile(samples)
    for _, dx, dy in targets:
        eye = extract_eye_features(moving_iris(dx, dy), INDICES, FrameSize(1000, 500))
        screen = map_to_screen(Point2D(eye.normalized_x, eye.normalized_y), profile.mapping)
        assert screen.x == pytest.approx(0.5 - dx / 0.04)
        assert screen.y == pytest.approx(0.5 + dy / 0.04)
