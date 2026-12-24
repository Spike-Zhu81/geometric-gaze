import argparse
import json
from dataclasses import replace
from pathlib import Path

from gaze_lab.calibration.build import build_profile
from gaze_lab.calibration.io import save_profile
from gaze_lab.calibration.models import CalibrationSample, CalibrationTarget
from gaze_lab.contracts import EyeFeatures, FaceFeatures, FrameSize, Point2D, ValidityReason
from gaze_lab.features.eyes import extract_eye_features
from gaze_lab.features.face import extract_face_features
from gaze_lab.features.indices import LEFT_IRIS, NOSE_TIP_INDEX, RIGHT_IRIS
from gaze_lab.landmarks.base import LandmarkProvider
from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider
from gaze_lab.session.io import iter_session_observations
from gaze_lab.session.io import load_session_metadata
from gaze_lab.session.models import SessionKind


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="从已录制会话生成五点标定档案")
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/face_landmarker.task"))
    return parser


def calibrate_session(
    session_path: Path,
    profile_path: Path,
    provider: LandmarkProvider,
) -> None:
    metadata = load_session_metadata(session_path)
    if metadata.kind is not SessionKind.CALIBRATION:
        raise ValueError("gaze-calibrate requires a calibration session")
    samples: list[CalibrationSample] = []
    for frame_index, observation in enumerate(iter_session_observations(session_path)):
        points = provider.detect(observation.frame_bgr, observation.timestamp_ms)
        try:
            target = CalibrationTarget(observation.target.name)
        except ValueError as error:
            raise ValueError(
                f"unexpected calibration target: {observation.target.name}"
            ) from error

        frame_size = FrameSize(
            width=observation.frame_bgr.shape[1],
            height=observation.frame_bgr.shape[0],
        )
        if points is None:
            invalid = EyeFeatures(0.0, 0.0, 0.0, 0.0, ValidityReason.NO_FACE)
            samples.append(CalibrationSample(
                target, invalid, invalid, FaceFeatures(Point2D(0.0, 0.0), 0.0, 0.0, 0.0),
                timestamp_ms=observation.timestamp_ms, frame_index=frame_index,
            ))
            continue
        samples.append(
            CalibrationSample(
                target=target,
                left_eye=extract_eye_features(points, LEFT_IRIS, frame_size),
                right_eye=extract_eye_features(points, RIGHT_IRIS, frame_size),
                face=extract_face_features(points, nose_index=NOSE_TIP_INDEX, frame_size=frame_size),
                timestamp_ms=observation.timestamp_ms,
                frame_index=frame_index,
            )
        )
    report = {
        "session_id": metadata.session_id,
        "participant_alias": metadata.participant_alias,
        "session_path": str(session_path.resolve()),
        "profile_path": str(profile_path.resolve()),
        "session_kind": metadata.kind.value,
    }
    try:
        built = build_profile(samples, diagnostics=report)
    except ValueError:
        _write_quality_report(profile_path, report)
        raise
    save_profile(
        replace(
            built,
            participant_alias=metadata.participant_alias,
            calibration_session_id=metadata.session_id,
            screen_width_px=metadata.screen_width_px,
            screen_height_px=metadata.screen_height_px,
        ),
        profile_path,
    )
    _write_quality_report(profile_path, report)


def _write_quality_report(profile_path: Path, report: dict) -> None:
    path = profile_path.with_suffix(".quality.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> int:
    provider = MediaPipeLandmarkProvider(args.model)
    try:
        calibrate_session(args.session, args.profile, provider)
    except ValueError as error:
        print(f"标定未通过：{error}")
        report_path = args.profile.with_suffix(".quality.json")
        if report_path.is_file():
            print(f"质量诊断：{report_path}")
        return 1
    finally:
        provider.close()
    print(f"标定档案已写入：{args.profile}")
    print(f"质量诊断：{args.profile.with_suffix('.quality.json')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))
