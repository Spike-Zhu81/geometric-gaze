import argparse
from pathlib import Path
from time import perf_counter

from gaze_lab.calibration.io import load_profile
from gaze_lab.contracts import FrameSize, ValidityReason
from gaze_lab.landmarks.base import LandmarkProvider
from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider
from gaze_lab.metrics.errors import (
    angular_error_deg,
    physical_error_cm,
    pixel_error,
)
from gaze_lab.metrics.summary import MetricRow
from gaze_lab.pipeline import GazePipeline
from gaze_lab.reporting.report import write_report
from gaze_lab.session.io import (
    iter_session_observations,
    load_session_metadata,
)
from gaze_lab.session.models import SessionKind


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="离线评估已录制的视线会话")
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument("--screen-width-cm", type=float)
    parser.add_argument("--screen-height-cm", type=float)
    parser.add_argument("--viewing-distance-cm", type=float)
    parser.add_argument("--condition", default="normal")
    return parser


def evaluate_session(
    session_path: Path,
    profile_path: Path,
    report_path: Path,
    provider: LandmarkProvider,
    *,
    screen_width_cm: float | None = None,
    screen_height_cm: float | None = None,
    viewing_distance_cm: float | None = None,
    condition: str = "normal",
) -> None:
    metadata = load_session_metadata(session_path)
    if metadata.kind is not SessionKind.EVALUATION:
        raise ValueError("gaze-evaluate requires an evaluation session")
    profile = load_profile(profile_path)
    if profile.participant_alias is None:
        raise ValueError("calibration profile is missing participant provenance")
    if profile.participant_alias != metadata.participant_alias:
        raise ValueError("calibration profile participant does not match session")
    if (
        profile.screen_width_px != metadata.screen_width_px
        or profile.screen_height_px != metadata.screen_height_px
    ):
        raise ValueError("calibration profile screen does not match session")
    pipeline = GazePipeline()
    rows: list[MetricRow] = []
    previous_timestamp: int | None = None
    previous_trial: tuple[str, int] | None = None

    observations = iter(iter_session_observations(session_path))
    frame_index = 0
    while True:
        processing_started = perf_counter()
        try:
            observation = next(observations)
        except StopIteration:
            break
        current_trial = (
            observation.target.name,
            observation.target.repetition,
        )
        if previous_trial is not None and current_trial != previous_trial:
            pipeline.reset()
        previous_trial = current_trial
        points = provider.detect(observation.frame_bgr, observation.timestamp_ms)
        frame_size = FrameSize(
            observation.frame_bgr.shape[1], observation.frame_bgr.shape[0]
        )
        prediction = pipeline.predict(
            points,
            frame_size,
            timestamp_ms=observation.timestamp_ms,
            profile=profile,
        )
        latency_ms = (perf_counter() - processing_started) * 1000.0
        source_fps = (
            1000.0 / (observation.timestamp_ms - previous_timestamp)
            if previous_timestamp is not None
            and observation.timestamp_ms > previous_timestamp
            else None
        )
        previous_timestamp = observation.timestamp_ms

        valid = (
            prediction.validity is ValidityReason.VALID
            and prediction.smoothed_point is not None
        )
        pixel_value: float | None = None
        physical_value: float | None = None
        angular_value: float | None = None
        if valid and prediction.smoothed_point is not None:
            pixel_value = pixel_error(
                prediction.smoothed_point,
                observation.target.normalized,
                width_px=metadata.screen_width_px,
                height_px=metadata.screen_height_px,
            )
            physical_value = physical_error_cm(
                prediction.smoothed_point,
                observation.target.normalized,
                width_cm=screen_width_cm,
                height_cm=screen_height_cm,
            )
            angular_value = angular_error_deg(
                physical_value, viewing_distance_cm=viewing_distance_cm
            )
        rows.append(
            MetricRow(
                participant_alias=metadata.participant_alias,
                session_id=metadata.session_id,
                frame_index=frame_index,
                timestamp_ms=observation.timestamp_ms,
                repetition=observation.target.repetition,
                target_name=observation.target.name,
                condition=condition,
                valid=valid,
                validity_reason=prediction.validity.value,
                pixel_error_px=pixel_value,
                physical_error_cm=physical_value,
                angular_error_deg=angular_value,
                source_fps=source_fps,
                processing_fps=(1000.0 / latency_ms if latency_ms > 0.0 else None),
                latency_ms=latency_ms,
            )
        )
        frame_index += 1
    write_report(rows, report_path)


def run(args: argparse.Namespace) -> int:
    provider = MediaPipeLandmarkProvider(args.model)
    try:
        evaluate_session(
            args.session,
            args.profile,
            args.report,
            provider,
            screen_width_cm=args.screen_width_cm,
            screen_height_cm=args.screen_height_cm,
            viewing_distance_cm=args.viewing_distance_cm,
            condition=args.condition,
        )
    finally:
        provider.close()
    print(f"评估报告已写入：{args.report}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))
