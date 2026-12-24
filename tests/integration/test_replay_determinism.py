import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from gaze_lab.calibration.models import CalibrationProfile, MappingReferences
from gaze_lab.contracts import FrameSize, Point2D, ValidityReason
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS
from gaze_lab.metrics.errors import pixel_error
from gaze_lab.metrics.summary import MetricRow
from gaze_lab.pipeline import GazePipeline
from gaze_lab.reporting.report import write_report


FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_session"
FRAME_SIZE = FrameSize(1000, 500)
PROFILE = CalibrationProfile(
    schema_version=1,
    base_left_iris_width=40.0,
    base_right_iris_width=40.0,
    base_yaw=0.0,
    k_cancel_x=0.8,
    mapping=MappingReferences(Point2D(0.0, 0.0), -1.0, 1.0, -1.0, 1.0),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def landmarks(*, pupil_x: float, blink: bool) -> tuple[Point2D, ...]:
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
    shift = pupil_x - 0.5
    points[300] = Point2D(0.5 - 5 * shift, 0.5)
    points[301] = Point2D(0.5 - 5 * shift, 0.5)
    return tuple(points)


def drawn_frame(pupil_x: float) -> np.ndarray:
    frame = np.full((FRAME_SIZE.height, FRAME_SIZE.width, 3), 245, dtype=np.uint8)
    x = int(pupil_x * FRAME_SIZE.width)
    frame[245:255, x - 5 : x + 5] = (0, 0, 0)
    return frame


class FixtureProvider:
    def __init__(self, points_by_timestamp: dict[int, tuple[Point2D, ...]]) -> None:
        self.points_by_timestamp = points_by_timestamp

    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> tuple[Point2D, ...] | None:
        return self.points_by_timestamp[timestamp_ms]

    def close(self) -> None:
        return None


def deterministic_clock() -> Iterator[float]:
    value = 0.0
    while True:
        yield value
        value += 0.001


def run_replay(records: Iterable[dict[str, Any]]) -> list[Any]:
    parameters = read_jsonl(FIXTURE / "landmark_parameters.jsonl")
    points_by_timestamp = {
        int(item["timestamp_ms"]): landmarks(
            pupil_x=float(item["pupil_x"]), blink=bool(item["blink"])
        )
        for item in parameters
    }
    pupil_by_timestamp = {
        int(item["timestamp_ms"]): float(item["pupil_x"])
        for item in parameters
    }
    provider = FixtureProvider(points_by_timestamp)
    clock = deterministic_clock()
    pipeline = GazePipeline(clock=lambda: next(clock))
    predictions = []
    for record in records:
        timestamp_ms = int(record["timestamp_ms"])
        frame = drawn_frame(pupil_by_timestamp[timestamp_ms])
        predictions.append(
            pipeline.predict(
                provider.detect(frame, timestamp_ms),
                FRAME_SIZE,
                timestamp_ms=timestamp_ms,
                profile=PROFILE,
            )
        )
    return predictions


def report_rows(records: list[dict[str, Any]], predictions: list[Any]) -> list[MetricRow]:
    rows: list[MetricRow] = []
    for frame_index, (record, prediction) in enumerate(
        zip(records, predictions, strict=True)
    ):
        target_payload = record["target"]
        target = Point2D(
            float(target_payload["normalized"]["x"]),
            float(target_payload["normalized"]["y"]),
        )
        valid = prediction.validity is ValidityReason.VALID
        error = (
            pixel_error(
                prediction.smoothed_point,
                target,
                width_px=FRAME_SIZE.width,
                height_px=FRAME_SIZE.height,
            )
            if valid and prediction.smoothed_point is not None
            else None
        )
        rows.append(
            MetricRow(
                participant_alias="synthetic",
                session_id="synthetic-replay",
                frame_index=frame_index,
                timestamp_ms=int(record["timestamp_ms"]),
                repetition=int(target_payload["repetition"]),
                target_name=str(target_payload["name"]),
                condition="normal",
                valid=valid,
                validity_reason=prediction.validity.value,
                pixel_error_px=error,
                physical_error_cm=None,
                angular_error_deg=None,
                source_fps=100.0,
                processing_fps=1000.0 / prediction.latency_ms,
                latency_ms=prediction.latency_ms,
            )
        )
    return rows


def test_synthetic_replay_is_deterministic(tmp_path: Path) -> None:
    records = read_jsonl(FIXTURE / "targets.jsonl")

    real_time_style = run_replay(iter(records))
    offline_style = run_replay(records)

    assert real_time_style == offline_style
    assert [item.validity for item in real_time_style] == [
        ValidityReason.VALID,
        ValidityReason.BLINK,
        ValidityReason.VALID,
    ]

    first_report = tmp_path / "first"
    second_report = tmp_path / "second"
    write_report(report_rows(records, real_time_style), first_report)
    write_report(report_rows(records, offline_style), second_report)
    assert (first_report / "summary.json").read_bytes() == (
        second_report / "summary.json"
    ).read_bytes()
