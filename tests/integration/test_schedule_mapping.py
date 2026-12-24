import pytest

from gaze_lab.calibration.build import build_profile
from gaze_lab.calibration.models import CalibrationSample, CalibrationTarget
from gaze_lab.contracts import EyeFeatures, FaceFeatures, Point2D
from gaze_lab.mapping.piecewise import map_to_screen
from gaze_lab.session.models import SessionKind
from gaze_lab.session.targets import build_schedule


def signal_for_target(target: Point2D) -> Point2D:
    return Point2D((target.x - 0.5) * 2.0, (target.y - 0.5) * 2.0)


def test_production_schedule_and_mapping_share_the_same_screen_anchors() -> None:
    samples: list[CalibrationSample] = []
    face = FaceFeatures(Point2D(0.5, 0.5), 0.5, 0.7, 0.0)
    for target in build_schedule(
        SessionKind.CALIBRATION, repetitions=1, seed=7
    ):
        signal = signal_for_target(target.normalized)
        eye = EyeFeatures(signal.x, signal.y, iris_width_px=10.0, openness=0.3)
        samples.extend(
            CalibrationSample(
                CalibrationTarget(target.name), eye, eye, face
            )
            for _ in range(20)
        )
    profile = build_profile(samples)

    evaluation = build_schedule(SessionKind.EVALUATION, repetitions=1, seed=9)
    for target in evaluation:
        mapped = map_to_screen(signal_for_target(target.normalized), profile.mapping)
        assert mapped.x == pytest.approx(target.normalized.x)
        assert mapped.y == pytest.approx(target.normalized.y)
