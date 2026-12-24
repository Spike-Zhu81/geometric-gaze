import json
from pathlib import Path

import pytest

from gaze_lab.calibration.io import load_profile, save_profile
from gaze_lab.calibration.models import CalibrationProfile, MappingReferences
from gaze_lab.contracts import Point2D


def valid_profile() -> CalibrationProfile:
    return CalibrationProfile(
        schema_version=1,
        base_left_iris_width=10.2,
        base_right_iris_width=9.8,
        base_yaw=0.02,
        k_cancel_x=0.8,
        mapping=MappingReferences(
            center=Point2D(0.0, 0.0),
            left=-0.9,
            right=1.1,
            top=-1.1,
            bottom=1.1,
        ),
    )


def test_profile_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    profile = valid_profile()

    save_profile(profile, path)

    assert load_profile(path) == profile
    assert not path.with_suffix(".json.tmp").exists()


def test_save_profile_rejects_unsupported_schema(tmp_path: Path) -> None:
    profile = valid_profile()
    unsupported = CalibrationProfile(
        schema_version=2,
        base_left_iris_width=profile.base_left_iris_width,
        base_right_iris_width=profile.base_right_iris_width,
        base_yaw=profile.base_yaw,
        k_cancel_x=profile.k_cancel_x,
        mapping=profile.mapping,
    )

    with pytest.raises(ValueError, match="unsupported calibration schema"):
        save_profile(unsupported, tmp_path / "profile.json")


def test_load_profile_rejects_unsupported_schema(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported calibration schema"):
        load_profile(path)


def test_profile_round_trip_preserves_provenance(tmp_path: Path) -> None:
    base = valid_profile()
    profile = CalibrationProfile(
        schema_version=base.schema_version,
        base_left_iris_width=base.base_left_iris_width,
        base_right_iris_width=base.base_right_iris_width,
        base_yaw=base.base_yaw,
        k_cancel_x=base.k_cancel_x,
        mapping=base.mapping,
        participant_alias="P01",
        calibration_session_id="P01-S1-CAL",
        screen_width_px=1920,
        screen_height_px=1080,
        algorithm_version=base.algorithm_version,
    )
    path = tmp_path / "profile.json"

    save_profile(profile, path)

    assert load_profile(path) == profile


@pytest.mark.parametrize("version", [None, "pdf-2d-v1", "eye-corner-screen-v2", "unknown-version"])
def test_load_rejects_incompatible_feature_version(tmp_path, version):
    path = tmp_path / "profile.json"
    save_profile(valid_profile(), path)
    payload = json.loads(path.read_text())
    if version is None:
        payload.pop("algorithm_version")
    else:
        payload["algorithm_version"] = version
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="incompatible.*recalibrate"):
        load_profile(path)


def test_profile_io_rejects_nonfinite_or_invalid_geometry(tmp_path: Path) -> None:
    profile = valid_profile()
    invalid = CalibrationProfile(
        schema_version=profile.schema_version,
        base_left_iris_width=float("nan"),
        base_right_iris_width=profile.base_right_iris_width,
        base_yaw=profile.base_yaw,
        k_cancel_x=profile.k_cancel_x,
        mapping=profile.mapping,
    )

    with pytest.raises(ValueError, match="invalid calibration profile"):
        save_profile(invalid, tmp_path / "profile.json")
