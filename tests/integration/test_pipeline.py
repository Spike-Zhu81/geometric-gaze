import pytest

from gaze_lab.calibration.models import CalibrationProfile, MappingReferences
from gaze_lab.contracts import FrameSize, Point2D, ValidityReason
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS
from gaze_lab.pipeline import GazePipeline


FRAME_SIZE = FrameSize(width=1000, height=500)
PROFILE = CalibrationProfile(
    schema_version=1,
    base_left_iris_width=40.0,
    base_right_iris_width=40.0,
    base_yaw=0.0,
    k_cancel_x=0.8,
    mapping=MappingReferences(
        center=Point2D(0.0, 0.0),
        left=-1.0,
        right=1.0,
        top=-1.0,
        bottom=1.0,
    ),
)


def synthetic_landmarks(
    *, pupil_x: float = 0.5, blink: bool = False
) -> tuple[Point2D, ...]:
    points = [Point2D(0.5, 0.5) for _ in range(478)]
    points[100] = Point2D(0.2, 0.2)
    points[200] = Point2D(0.8, 0.8)

    for indices in (LEFT_IRIS, RIGHT_IRIS):
        points[indices.center] = Point2D(pupil_x, 0.5)
        points[indices.horizontal_a] = Point2D(pupil_x - 0.02, 0.5)
        points[indices.horizontal_b] = Point2D(pupil_x + 0.02, 0.5)
        points[indices.vertical_a] = Point2D(pupil_x, 0.48)
        points[indices.vertical_b] = Point2D(pupil_x, 0.52)
        lid_y = 0.5 if blink else 0.46
        points[indices.upper_lid] = Point2D(0.5, lid_y)
        points[indices.lower_lid] = Point2D(0.5, 1.0 - lid_y)
        points[indices.eye_corner_a] = Point2D(0.4, 0.5)
        points[indices.eye_corner_b] = Point2D(0.6, 0.5)

    # Keep the face centroid fixed while both five-point irises move.
    pupil_shift = pupil_x - 0.5
    points[300] = Point2D(0.5 - 5 * pupil_shift, 0.5)
    points[301] = Point2D(0.5 - 5 * pupil_shift, 0.5)
    return tuple(points)


def test_pipeline_returns_all_stages_for_valid_frame() -> None:
    result = GazePipeline().predict(
        synthetic_landmarks(), FRAME_SIZE, timestamp_ms=100, profile=PROFILE
    )

    assert result.validity is ValidityReason.VALID
    assert result.raw_signal == Point2D(0.0, 0.0)
    assert result.corrected_signal == Point2D(0.0, 0.0)
    assert result.screen_point == Point2D(0.5, 0.5)
    assert result.smoothed_point == Point2D(0.5, 0.5)
    assert result.left_weight == pytest.approx(0.5)
    assert result.right_weight == pytest.approx(0.5)
    assert result.yaw_delta == pytest.approx(0.0)
    assert result.latency_ms >= 0.0


def test_blink_does_not_update_pipeline_ema() -> None:
    pipeline = GazePipeline()
    pipeline.predict(
        synthetic_landmarks(), FRAME_SIZE, timestamp_ms=100, profile=PROFILE
    )

    blink = pipeline.predict(
        synthetic_landmarks(blink=True),
        FRAME_SIZE,
        timestamp_ms=110,
        profile=PROFILE,
    )
    after_blink = pipeline.predict(
        synthetic_landmarks(pupil_x=0.52),
        FRAME_SIZE,
        timestamp_ms=120,
        profile=PROFILE,
    )

    assert blink.validity is ValidityReason.BLINK
    assert blink.screen_point is None
    assert blink.smoothed_point is None
    assert after_blink.screen_point == Point2D(0.25, 0.5)
    assert after_blink.smoothed_point == Point2D(pytest.approx(0.45), 0.5)


def test_pipeline_distinguishes_no_face_and_missing_landmarks() -> None:
    pipeline = GazePipeline()

    no_face = pipeline.predict(
        None, FRAME_SIZE, timestamp_ms=100, profile=PROFILE
    )
    missing = pipeline.predict(
        synthetic_landmarks()[:-1],
        FRAME_SIZE,
        timestamp_ms=110,
        profile=PROFILE,
    )

    assert no_face.validity is ValidityReason.NO_FACE
    assert missing.validity is ValidityReason.MISSING_LANDMARKS


def test_long_invalid_period_resets_stale_ema_state() -> None:
    pipeline = GazePipeline()
    pipeline.predict(
        synthetic_landmarks(), FRAME_SIZE, timestamp_ms=100, profile=PROFILE
    )
    pipeline.predict(None, FRAME_SIZE, timestamp_ms=200, profile=PROFILE)
    pipeline.predict(None, FRAME_SIZE, timestamp_ms=800, profile=PROFILE)

    recovered = pipeline.predict(
        synthetic_landmarks(pupil_x=0.52),
        FRAME_SIZE,
        timestamp_ms=810,
        profile=PROFILE,
    )

    assert recovered.screen_point == Point2D(0.25, 0.5)
    assert recovered.smoothed_point == Point2D(0.25, 0.5)
