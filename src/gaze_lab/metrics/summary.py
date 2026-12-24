from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, median
from typing import Any


@dataclass(frozen=True, slots=True)
class MetricRow:
    participant_alias: str
    session_id: str
    frame_index: int
    timestamp_ms: int
    repetition: int
    target_name: str
    condition: str
    valid: bool
    validity_reason: str
    pixel_error_px: float | None
    physical_error_cm: float | None
    angular_error_deg: float | None
    source_fps: float | None
    processing_fps: float | None
    latency_ms: float | None


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return (
        ordered[lower_index] * (1.0 - fraction)
        + ordered[upper_index] * fraction
    )


def _describe(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    return {
        "count": len(values),
        "mean": fmean(values),
        "median": median(values),
        "p95": _percentile(values, 0.95),
    }


def summarize_rows(rows: Sequence[MetricRow]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[MetricRow]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row.participant_alias,
                row.session_id,
                row.target_name,
                row.condition,
            )
        ].append(row)

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped):
        group = grouped[key]
        valid_rows = [row for row in group if row.valid]

        def valid_values(field: str) -> list[float]:
            values = [getattr(row, field) for row in valid_rows]
            return [float(value) for value in values if value is not None]

        source_fps_values = [
            row.source_fps for row in group if row.source_fps is not None
        ]
        processing_fps_values = [
            row.processing_fps
            for row in group
            if row.processing_fps is not None
        ]
        latency_values = [
            row.latency_ms for row in group if row.latency_ms is not None
        ]
        invalid_counts = Counter(
            row.validity_reason for row in group if not row.valid
        )
        summaries.append(
            {
                "participant_alias": key[0],
                "session_id": key[1],
                "target_name": key[2],
                "condition": key[3],
                "count": len(group),
                "valid_count": len(valid_rows),
                "invalid_rate": 1.0 - len(valid_rows) / len(group),
                "invalid_reason_counts": dict(sorted(invalid_counts.items())),
                "invalid_reason_rates": {
                    reason: count / len(group)
                    for reason, count in sorted(invalid_counts.items())
                },
                "pixel_error_px": _describe(valid_values("pixel_error_px")),
                "physical_error_cm": _describe(
                    valid_values("physical_error_cm")
                ),
                "angular_error_deg": _describe(
                    valid_values("angular_error_deg")
                ),
                "source_fps_median": (
                    median(source_fps_values) if source_fps_values else None
                ),
                "processing_fps_median": (
                    median(processing_fps_values)
                    if processing_fps_values
                    else None
                ),
                "processing_fps_p05": (
                    _percentile(processing_fps_values, 0.05)
                    if processing_fps_values
                    else None
                ),
                "latency_ms_median": (
                    median(latency_values) if latency_values else None
                ),
            }
        )
    return summaries
