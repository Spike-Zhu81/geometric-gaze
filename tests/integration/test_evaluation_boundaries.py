from pathlib import Path

import numpy as np
import pytest

from gaze_lab.apps import evaluate
from gaze_lab.calibration.io import save_profile
from gaze_lab.calibration.models import CalibrationProfile, MappingReferences
from gaze_lab.contracts import Point2D
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS
from gaze_lab.metrics.summary import MetricRow
from gaze_lab.session.io import SessionObservation
from gaze_lab.session.models import ScreenTarget, SessionKind, SessionMetadata


def landmarks(pupil_x: float) -> tuple[Point2D, ...]:
    points = [Point2D(0.5, 0.5) for _ in range(478)]
    points[100] = Point2D(0.2, 0.2)
    points[200] = Point2D(0.8, 0.8)
    for indices in (LEFT_IRIS, RIGHT_IRIS):
        points[indices.center] = Point2D(pupil_x, 0.5)
        points[indices.horizontal_a] = Point2D(pupil_x - 0.02, 0.5)
        points[indices.horizontal_b] = Point2D(pupil_x + 0.02, 0.5)
        points[indices.vertical_a] = Point2D(pupil_x, 0.48)
        points[indices.vertical_b] = Point2D(pupil_x, 0.52)
        points[indices.upper_lid] = Point2D(0.5, 0.46)
        points[indices.lower_lid] = Point2D(0.5, 0.54)
        points[indices.eye_corner_a] = Point2D(0.4, 0.5)
        points[indices.eye_corner_b] = Point2D(0.6, 0.5)
    shift = pupil_x - 0.5
    points[300] = Point2D(0.5 - 5 * shift, 0.5)
    points[301] = Point2D(0.5 - 5 * shift, 0.5)
    return tuple(points)


class Provider:
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        return landmarks(0.5 if timestamp_ms == 100 else 0.46)

    def close(self) -> None:
        return None


def test_evaluation_resets_ema_at_trial_boundary(
    tmp_path: Path, monkeypatch
) -> None:
    metadata = SessionMetadata(
        1,
        "P01",
        "P01-S1-EVAL",
        SessionKind.EVALUATION,
        "2026-08-14T00:00:00+09:00",
        1000,
        500,
        9,
    )
    profile = CalibrationProfile(
        1,
        40.0,
        40.0,
        0.0,
        0.8,
        MappingReferences(Point2D(0.0, 0.0), -1.0, 1.0, -1.0, 1.0),
        participant_alias="P01",
        calibration_session_id="P01-S1-CAL",
        screen_width_px=1000,
        screen_height_px=500,
    )
    profile_path = tmp_path / "profile.json"
    save_profile(profile, profile_path)
    frame = np.zeros((500, 1000, 3), dtype=np.uint8)
    observations = (
        SessionObservation(100, ScreenTarget("center", Point2D(0.5, 0.5), 0), frame),
        SessionObservation(200, ScreenTarget("center_right", Point2D(1.0, 0.5), 0), frame),
    )
    captured: list[MetricRow] = []
    monkeypatch.setattr(evaluate, "load_session_metadata", lambda path: metadata)
    monkeypatch.setattr(
        evaluate, "iter_session_observations", lambda path: iter(observations)
    )
    monkeypatch.setattr(
        evaluate, "write_report", lambda rows, path: captured.extend(rows)
    )

    evaluate.evaluate_session(
        tmp_path / "session",
        profile_path,
        tmp_path / "report",
        Provider(),
    )

    assert [row.pixel_error_px for row in captured] == pytest.approx([0.0, 0.0], abs=1e-9)
