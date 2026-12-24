import pytest

from gaze_lab.contracts import Point2D
from gaze_lab.features.face import extract_face_features


def test_yaw_proxy_is_invariant_to_uniform_scale_and_translation() -> None:
    original = (
        Point2D(0.2, 0.2),
        Point2D(0.8, 0.8),
        Point2D(0.6, 0.5),
    )
    transformed = tuple(
        Point2D(point.x * 0.5 + 0.1, point.y * 0.5 + 0.2)
        for point in original
    )

    original_features = extract_face_features(original, nose_index=2)
    transformed_features = extract_face_features(transformed, nose_index=2)

    assert original_features.current_yaw == pytest.approx(
        transformed_features.current_yaw
    )


def test_face_features_use_centroid_and_bounding_dimensions() -> None:
    points = (
        Point2D(0.2, 0.1),
        Point2D(0.8, 0.9),
        Point2D(0.6, 0.5),
    )

    result = extract_face_features(points, nose_index=2)

    assert result.centroid == Point2D(pytest.approx(0.533333), pytest.approx(0.5))
    assert result.face_width == pytest.approx(0.6)
    assert result.face_height == pytest.approx(0.8)
    assert result.current_yaw == pytest.approx((0.6 - 0.5333333333333333) / 0.6)


def test_face_features_reject_degenerate_geometry() -> None:
    with pytest.raises(ValueError, match="face dimensions"):
        extract_face_features((Point2D(0.5, 0.2), Point2D(0.5, 0.8)), nose_index=0)
