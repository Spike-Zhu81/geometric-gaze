from dataclasses import replace
from math import cos, sin, radians

import pytest

from gaze_lab.calibration.models import CalibrationProfile, MappingReferences
from gaze_lab.contracts import FrameSize, Point2D, ValidityReason
from gaze_lab.features.eyes import extract_eye_features
from gaze_lab.features.face import extract_face_features
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS
from gaze_lab.pipeline import GazePipeline


SIZE = FrameSize(1000, 500)


def face_points():
    points = [Point2D(0.5, 0.5) for _ in range(478)]
    points[100], points[200] = Point2D(0.2, 0.15), Point2D(0.8, 0.85)
    # Offset nose so camera-axis roll would previously contaminate yaw.
    points[1] = Point2D(0.51, 0.65)
    for eye, x in ((RIGHT_IRIS, 0.35), (LEFT_IRIS, 0.65)):
        points[eye.eye_corner_a] = Point2D(x - 0.08, 0.4)
        points[eye.eye_corner_b] = Point2D(x + 0.08, 0.4)
        points[eye.upper_lid] = Point2D(x, 0.36)
        points[eye.lower_lid] = Point2D(x, 0.44)
        points[eye.center] = Point2D(x + 0.008, 0.39)
        points[eye.horizontal_a] = Point2D(x - 0.012, 0.39)
        points[eye.horizontal_b] = Point2D(x + 0.028, 0.39)
        points[eye.vertical_a] = Point2D(x + 0.008, 0.35)
        points[eye.vertical_b] = Point2D(x + 0.008, 0.43)
    return tuple(points)


def rotate(points, degrees):
    c, s = cos(radians(degrees)), sin(radians(degrees))
    result = []
    for p in points:
        x, y = (p.x - 0.5) * SIZE.width, (p.y - 0.5) * SIZE.height
        result.append(Point2D(0.5 + (c*x - s*y)/SIZE.width,
                              0.5 + (s*x + c*y)/SIZE.height))
    return tuple(result)


@pytest.mark.parametrize('degrees', [-25, -10, 10, 25])
@pytest.mark.parametrize('eye', [LEFT_IRIS, RIGHT_IRIS])
def test_eye_local_signal_survives_pixel_space_roll(degrees, eye):
    a = extract_eye_features(face_points(), eye, SIZE)
    b = extract_eye_features(rotate(face_points(), degrees), eye, SIZE)
    assert b.normalized_x == pytest.approx(a.normalized_x)
    assert b.normalized_y == pytest.approx(a.normalized_y)
    assert b.iris_width_px == pytest.approx(a.iris_width_px)
    assert b.openness == pytest.approx(a.openness)


@pytest.mark.parametrize('degrees', [-25, 25])
def test_yaw_proxy_does_not_change_under_roll(degrees):
    a = extract_face_features(face_points(), nose_index=1, frame_size=SIZE)
    b = extract_face_features(rotate(face_points(), degrees), nose_index=1, frame_size=SIZE)
    assert b.current_yaw == pytest.approx(a.current_yaw)
    assert b.roll_radians == pytest.approx(radians(degrees))


def test_pipeline_has_same_prediction_for_rigid_roll_and_rejects_extreme_tilt():
    profile = CalibrationProfile(1, 40, 40, 0, 0.8,
        MappingReferences(Point2D(0, 0), -1, 1, -1, 1))
    base = GazePipeline().predict(face_points(), SIZE, timestamp_ms=1, profile=profile)
    tilted = GazePipeline().predict(rotate(face_points(), 20), SIZE, timestamp_ms=1, profile=profile)
    assert tilted.validity == ValidityReason.VALID
    assert tilted.screen_point.x == pytest.approx(base.screen_point.x)
    assert tilted.screen_point.y == pytest.approx(base.screen_point.y)
    assert tilted.roll_radians == pytest.approx(radians(20))
    extreme = GazePipeline().predict(rotate(face_points(), 40), SIZE, timestamp_ms=2, profile=profile)
    assert extreme.validity == ValidityReason.POSE_OUT_OF_RANGE
    assert extreme.smoothed_point is None


def test_reversing_corner_index_order_does_not_reverse_signal():
    eye = replace(LEFT_IRIS, eye_corner_a=LEFT_IRIS.eye_corner_b,
                  eye_corner_b=LEFT_IRIS.eye_corner_a)
    a = extract_eye_features(rotate(face_points(), 15), LEFT_IRIS, SIZE)
    b = extract_eye_features(rotate(face_points(), 15), eye, SIZE)
    assert b == a


def test_calibration_rejects_roll_beyond_supported_range():
    from gaze_lab.calibration.build import build_profile
    from gaze_lab.calibration.models import CalibrationSample, CalibrationTarget
    from gaze_lab.contracts import EyeFeatures, FaceFeatures

    eye = EyeFeatures(0, 0, 20, 0.3)
    face = FaceFeatures(Point2D(0.5, 0.5), 0.6, 0.6, 0, radians(40))
    samples = [CalibrationSample(t, eye, eye, face) for t in CalibrationTarget for _ in range(20)]
    with pytest.raises(ValueError, match='pose_out_of_range: roll'):
        build_profile(samples)
