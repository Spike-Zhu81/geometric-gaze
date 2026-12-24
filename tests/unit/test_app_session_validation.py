from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from gaze_lab.apps.calibrate import calibrate_session
from gaze_lab.apps.evaluate import evaluate_session
from gaze_lab.calibration.io import save_profile
from gaze_lab.calibration.models import CalibrationProfile, MappingReferences
from gaze_lab.contracts import Point2D
from gaze_lab.session.models import SessionKind, SessionMetadata


class UnusedProvider:
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        raise AssertionError("provider should not run before session validation")

    def close(self) -> None:
        return None


def write_metadata(path: Path, *, kind: SessionKind, alias: str = "P01") -> None:
    path.mkdir(parents=True)
    metadata = SessionMetadata(
        schema_version=1,
        participant_alias=alias,
        session_id=f"{alias}-S1-{kind.value}",
        kind=kind,
        created_at="2026-08-14T00:00:00+09:00",
        screen_width_px=1920,
        screen_height_px=1080,
        random_seed=7,
    )
    (path / "metadata.json").write_text(
        json.dumps(asdict(metadata)), encoding="utf-8"
    )


def profile(alias: str) -> CalibrationProfile:
    return CalibrationProfile(
        schema_version=1,
        base_left_iris_width=10.0,
        base_right_iris_width=10.0,
        base_yaw=0.0,
        k_cancel_x=0.8,
        mapping=MappingReferences(Point2D(0.0, 0.0), -1.0, 1.0, -1.0, 1.0),
        participant_alias=alias,
        calibration_session_id=f"{alias}-S1-calibration",
        screen_width_px=1920,
        screen_height_px=1080,
    )


def test_calibration_rejects_evaluation_session(tmp_path: Path) -> None:
    session = tmp_path / "evaluation"
    write_metadata(session, kind=SessionKind.EVALUATION)

    with pytest.raises(ValueError, match="calibration session"):
        calibrate_session(session, tmp_path / "profile.json", UnusedProvider())


def test_evaluation_rejects_calibration_session(tmp_path: Path) -> None:
    session = tmp_path / "calibration"
    write_metadata(session, kind=SessionKind.CALIBRATION)
    profile_path = tmp_path / "profile.json"
    save_profile(profile("P01"), profile_path)

    with pytest.raises(ValueError, match="evaluation session"):
        evaluate_session(
            session,
            profile_path,
            tmp_path / "report",
            UnusedProvider(),
        )


def test_evaluation_rejects_profile_for_another_participant(tmp_path: Path) -> None:
    session = tmp_path / "evaluation"
    write_metadata(session, kind=SessionKind.EVALUATION, alias="P02")
    profile_path = tmp_path / "profile.json"
    save_profile(profile("P01"), profile_path)

    with pytest.raises(ValueError, match="participant"):
        evaluate_session(
            session,
            profile_path,
            tmp_path / "report",
            UnusedProvider(),
        )
