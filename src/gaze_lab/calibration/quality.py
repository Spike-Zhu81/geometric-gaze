"""Deterministic temporal quality checks; independent of screen targets."""

from math import ceil, sqrt
from statistics import median, pstdev
from typing import Any, Sequence

from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import Point2D


QUALITY_VERSION = "stable-axis-v1"


def robust_sigma(values: Sequence[float]) -> float:
    center = median(values)
    return 1.4826 * median(abs(value - center) for value in values)


def axis_stats(values: Sequence[float]) -> dict[str, float]:
    center = median(values)
    n = len(values)
    blocks = [median(values[i * n // 3:(i + 1) * n // 3]) for i in range(3)]
    differences = [b - a for a, b in zip(values, values[1:])]
    return {
        "median": center,
        "std": pstdev(values),
        "robust_sigma": robust_sigma(values),
        "max_residual": max(abs(value - center) for value in values),
        "block_median_spread": max(blocks) - min(blocks),
        "step_noise": robust_sigma(differences) / sqrt(2),
    }


def summarize(points: Sequence[Point2D]) -> dict[str, dict[str, float]]:
    return {axis: axis_stats([getattr(point, axis) for point in points])
            for axis in ("x", "y")}


def select_stable(
    points: Sequence[Point2D],
    frame_indices: Sequence[int],
    timestamps: Sequence[int | None],
    total_count: int,
    config: AlgorithmConfig,
    report: dict[str, Any],
) -> list[int]:
    """Return offsets into valid points, longest interval then earliest on ties.

    Selection never uses a target's intended position or mapping error. Frames
    outside the interval remain in the report; no in-interval outliers are removed.
    """
    n = len(points)
    minimum = max(config.min_calibration_samples,
                  ceil(config.min_calibration_coverage * total_count))
    report.update(selected_count=0, selected_frame_indices=[],
                  excluded_frame_indices=list(frame_indices),
                  minimum_selected_count=minimum, raw=summarize(points))
    if any(b <= a for a, b in zip(frame_indices, frame_indices[1:])):
        raise ValueError("frame indices must be strictly increasing")
    timed = any(t is not None for t in timestamps)
    if timed and (any(t is None for t in timestamps)
                  or any(b <= a for a, b in zip(timestamps, timestamps[1:]))):
        raise ValueError("timestamps must be complete and strictly increasing")
    breaks = [b != a + 1 for a, b in zip(frame_indices, frame_indices[1:])]
    if timed:
        breaks = [broken or b - a > config.max_calibration_gap_ms
                  for broken, a, b in zip(breaks, timestamps, timestamps[1:])]
    floor = config.calibration_motion_floor
    for count in range(n, minimum - 1, -1):
        for start in range(n - count + 1):
            stop = start + count
            if any(breaks[start:stop - 1]):
                continue
            duration = timestamps[stop - 1] - timestamps[start] if timed else None
            if timed and duration < config.min_calibration_duration_ms:
                continue
            stats = summarize(points[start:stop])
            stable = all(
                s["std"] <= config.max_calibration_std
                and s["max_residual"] <= max(floor, 4 * s["robust_sigma"])
                and s["block_median_spread"] <= max(floor, 3 * s["step_noise"])
                and abs(s["median"] - report["raw"][axis]["median"])
                <= max(floor, 3 * s["std"])
                for axis, s in stats.items()
            )
            if stable:
                offsets = list(range(start, stop))
                report.update(
                    selected_count=count, coverage=count / total_count,
                    selected_frame_indices=list(frame_indices[start:stop]),
                    excluded_frame_indices=list(frame_indices[:start]) + list(frame_indices[stop:]),
                    start_ms=timestamps[start], end_ms=timestamps[stop - 1],
                    duration_ms=duration, selected=stats,
                    selection_rule="longest_contiguous_then_earliest",
                )
                return offsets
    raise ValueError(
        "no stable representative interval meets count, duration, coverage, "
        "noise, drift and continuity checks"
    )
