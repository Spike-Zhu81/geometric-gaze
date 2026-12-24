from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
from typing import Any

from gaze_lab.calibration.models import ALGORITHM_VERSION, CalibrationProfile, MappingReferences
from gaze_lab.contracts import Point2D


SCHEMA_VERSION = 1


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid numeric calibration field: {field}")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"invalid numeric calibration field: {field}")
    return result


def _optional_string(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid calibration field: {field}")
    return value


def _optional_positive_int(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"invalid calibration field: {field}")
    return value


def _validate_profile(profile: CalibrationProfile) -> None:
    if profile.algorithm_version != ALGORITHM_VERSION:
        raise ValueError("incompatible calibration algorithm; recalibrate with gaze-calibrate")
    values = (
        profile.base_left_iris_width,
        profile.base_right_iris_width,
        profile.base_yaw,
        profile.k_cancel_x,
        profile.mapping.center.x,
        profile.mapping.center.y,
        profile.mapping.left,
        profile.mapping.right,
        profile.mapping.top,
        profile.mapping.bottom,
    )
    screens_match = (profile.screen_width_px is None) == (
        profile.screen_height_px is None
    )
    provenance_matches = (profile.participant_alias is None) == (
        profile.calibration_session_id is None
    )
    if not (
        all(isfinite(value) for value in values)
        and profile.base_left_iris_width > 0.0
        and profile.base_right_iris_width > 0.0
        and profile.mapping.left < profile.mapping.center.x < profile.mapping.right
        and profile.mapping.top < profile.mapping.center.y < profile.mapping.bottom
        and screens_match
        and provenance_matches
        and (profile.screen_width_px is None or profile.screen_width_px > 0)
        and (profile.screen_height_px is None or profile.screen_height_px > 0)
        and bool(profile.algorithm_version)
    ):
        raise ValueError("invalid calibration profile")


def save_profile(profile: CalibrationProfile, path: Path) -> None:
    """Atomically persist a versioned calibration profile as JSON."""
    if profile.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported calibration schema: {profile.schema_version}"
        )
    _validate_profile(profile)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(asdict(profile), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_profile(path: Path) -> CalibrationProfile:
    """Load and explicitly reconstruct a supported calibration profile."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("calibration profile must be a JSON object")

    schema_version = payload.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported calibration schema: {schema_version}")

    mapping_payload = payload.get("mapping")
    if not isinstance(mapping_payload, dict):
        raise ValueError("invalid calibration mapping")
    center_payload = mapping_payload.get("center")
    if not isinstance(center_payload, dict):
        raise ValueError("invalid calibration center")

    mapping = MappingReferences(
        center=Point2D(
            _number(center_payload.get("x"), "mapping.center.x"),
            _number(center_payload.get("y"), "mapping.center.y"),
        ),
        left=_number(mapping_payload.get("left"), "mapping.left"),
        right=_number(mapping_payload.get("right"), "mapping.right"),
        top=_number(mapping_payload.get("top"), "mapping.top"),
        bottom=_number(mapping_payload.get("bottom"), "mapping.bottom"),
    )
    algorithm_version = _optional_string(
        payload.get("algorithm_version", "pdf-2d-v1"), "algorithm_version"
    )
    if algorithm_version != ALGORITHM_VERSION:
        raise ValueError("incompatible calibration algorithm; recalibrate with gaze-calibrate")
    profile = CalibrationProfile(
        schema_version=SCHEMA_VERSION,
        base_left_iris_width=_number(
            payload.get("base_left_iris_width"), "base_left_iris_width"
        ),
        base_right_iris_width=_number(
            payload.get("base_right_iris_width"), "base_right_iris_width"
        ),
        base_yaw=_number(payload.get("base_yaw"), "base_yaw"),
        k_cancel_x=_number(payload.get("k_cancel_x"), "k_cancel_x"),
        mapping=mapping,
        participant_alias=_optional_string(
            payload.get("participant_alias"), "participant_alias"
        ),
        calibration_session_id=_optional_string(
            payload.get("calibration_session_id"), "calibration_session_id"
        ),
        screen_width_px=_optional_positive_int(
            payload.get("screen_width_px"), "screen_width_px"
        ),
        screen_height_px=_optional_positive_int(
            payload.get("screen_height_px"), "screen_height_px"
        ),
        algorithm_version=algorithm_version,
    )
    _validate_profile(profile)
    return profile
