from collections.abc import Sequence
from dataclasses import asdict
from math import isfinite, radians
from statistics import median
from typing import Any

from gaze_lab.calibration.models import (
    CalibrationProfile,
    CalibrationSample,
    CalibrationTarget,
    MappingReferences,
)
from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import Point2D, ValidityReason
from gaze_lab.features.eyes import fuse_eyes
from gaze_lab.head_pose.pdf_correction import apply_pdf_head_correction
from gaze_lab.stabilization.blink import eyes_are_open
from gaze_lab.calibration.quality import QUALITY_VERSION, select_stable


def _is_valid_sample(
    sample: CalibrationSample, config: AlgorithmConfig
) -> bool:
    return (
        sample.left_eye.validity is ValidityReason.VALID
        and sample.right_eye.validity is ValidityReason.VALID
        and eyes_are_open(
            sample.left_eye,
            sample.right_eye,
            threshold=config.min_eye_openness,
        )
        and all(
            isfinite(value)
            for value in (
                sample.left_eye.normalized_x,
                sample.left_eye.normalized_y,
                sample.left_eye.iris_width_px,
                sample.left_eye.openness,
                sample.right_eye.normalized_x,
                sample.right_eye.normalized_y,
                sample.right_eye.iris_width_px,
                sample.right_eye.openness,
                sample.face.centroid.x,
                sample.face.centroid.y,
                sample.face.face_width,
                sample.face.face_height,
                sample.face.current_yaw,
                sample.face.roll_radians,
            )
        )
        and sample.left_eye.iris_width_px > 0.0
        and sample.right_eye.iris_width_px > 0.0
        and sample.face.face_width > 0.0
        and sample.face.face_height > 0.0
    )


def build_profile(
    samples: Sequence[CalibrationSample],
    config: AlgorithmConfig = AlgorithmConfig(),
    *,
    diagnostics: dict[str, Any] | None = None,
) -> CalibrationProfile:
    """Build five-point references and optionally expose a quality audit."""
    report = diagnostics if diagnostics is not None else {}
    report.update(quality_version=QUALITY_VERSION, config=asdict(config),
                  status="running", targets={}, directions={})
    try:
        result = _build_profile(samples, config, report)
    except ValueError as error:
        report.update(status="rejected", error=str(error))
        raise
    report.update(status="accepted", error=None)
    return result


def _build_profile(
    samples: Sequence[CalibrationSample], config: AlgorithmConfig,
    report: dict[str, Any],
) -> CalibrationProfile:
    grouped: dict[CalibrationTarget, list[tuple[int, CalibrationSample]]] = {
        target: [] for target in CalibrationTarget
    }
    all_frames: dict[CalibrationTarget, list[int]] = {
        target: [] for target in CalibrationTarget
    }
    for index, sample in enumerate(samples):
        frame_index = sample.frame_index if sample.frame_index is not None else index
        all_frames[sample.target].append(frame_index)
        if _is_valid_sample(sample, config):
            grouped[sample.target].append((frame_index, sample))

    for target, target_samples in grouped.items():
        valid_indices = {index for index, _ in target_samples}
        report["targets"][target.value] = {
            "total_count": len(all_frames[target]), "valid_count": len(target_samples),
            "selected_count": 0,
            "invalid_frame_indices": [i for i in all_frames[target] if i not in valid_indices],
        }

    for target, target_samples in grouped.items():
        if not target_samples:
            raise ValueError(f"missing calibration target: {target.value}")
        if len(target_samples) < config.min_calibration_samples:
            raise ValueError(f"insufficient calibration samples: {target.value}")

    center_samples = grouped[CalibrationTarget.CENTER]
    base_left_width = median(
        sample.left_eye.iris_width_px for _, sample in center_samples
    )
    base_right_width = median(
        sample.right_eye.iris_width_px for _, sample in center_samples
    )
    base_yaw = median(sample.face.current_yaw for _, sample in center_samples)
    report["baseline"] = {"left_iris_width": base_left_width,
                          "right_iris_width": base_right_width, "yaw": base_yaw}

    target_centers: dict[CalibrationTarget, Point2D] = {}
    failures: list[str] = []
    for target, target_samples in grouped.items():
        corrected_points: list[Point2D] = []
        for _, sample in target_samples:
            if abs(sample.face.roll_radians) > radians(config.max_abs_roll_deg):
                raise ValueError(f"pose_out_of_range: roll at {target.value}")
            fused = fuse_eyes(
                sample.left_eye,
                sample.right_eye,
                baseline_left_width_px=base_left_width,
                baseline_right_width_px=base_right_width,
            )
            corrected_points.append(
                apply_pdf_head_correction(
                    fused,
                    current_yaw=sample.face.current_yaw,
                    base_yaw=base_yaw,
                    k_cancel_x=config.k_cancel_x,
                    max_abs_delta=config.max_abs_yaw_delta,
                )
            )

        detail = report["targets"][target.value]
        indices = [index for index, _ in target_samples]
        timestamps = [sample.timestamp_ms for _, sample in target_samples]
        detail["valid_frames"] = [
            {"frame_index": index, "timestamp_ms": timestamp, "x": point.x, "y": point.y}
            for index, timestamp, point in zip(indices, timestamps, corrected_points)
        ]
        try:
            selected = select_stable(
                corrected_points, indices, timestamps, len(all_frames[target]), config, detail
            )
        except ValueError as error:
            detail["error"] = str(error)
            failures.append(f"{target.value}: {error}")
            continue
        selected_indices = set(detail["selected_frame_indices"])
        detail["excluded_frame_indices"] = [i for i in all_frames[target] if i not in selected_indices]
        detail["error"] = None
        target_centers[target] = Point2D(
            median(corrected_points[i].x for i in selected),
            median(corrected_points[i].y for i in selected),
        )

    if failures:
        raise ValueError("unstable calibration target: " + "; ".join(failures))

    top_left = target_centers[CalibrationTarget.TOP_LEFT]
    top_right = target_centers[CalibrationTarget.TOP_RIGHT]
    bottom_left = target_centers[CalibrationTarget.BOTTOM_LEFT]
    bottom_right = target_centers[CalibrationTarget.BOTTOM_RIGHT]
    mapping = MappingReferences(
        center=target_centers[CalibrationTarget.CENTER],
        left=(top_left.x + bottom_left.x) / 2.0,
        right=(top_right.x + bottom_right.x) / 2.0,
        top=(top_left.y + top_right.y) / 2.0,
        bottom=(bottom_left.y + bottom_right.y) / 2.0,
    )
    center = target_centers[CalibrationTarget.CENTER]
    direction_specs = {
        "left": ("x", -1, (CalibrationTarget.TOP_LEFT, CalibrationTarget.BOTTOM_LEFT)),
        "right": ("x", 1, (CalibrationTarget.TOP_RIGHT, CalibrationTarget.BOTTOM_RIGHT)),
        "top": ("y", -1, (CalibrationTarget.TOP_LEFT, CalibrationTarget.TOP_RIGHT)),
        "bottom": ("y", 1, (CalibrationTarget.BOTTOM_LEFT, CalibrationTarget.BOTTOM_RIGHT)),
    }
    for name, (axis, sign, corners) in direction_specs.items():
        contributors = (CalibrationTarget.CENTER, *corners)
        noise = max(report["targets"][t.value]["selected"][axis]["std"] for t in contributors)
        required = max(config.min_mapping_span, config.calibration_noise_multiplier * noise)
        span = sign * (getattr(mapping, name) - getattr(center, axis))
        corner_spans = [sign * (getattr(target_centers[t], axis) - getattr(center, axis)) for t in corners]
        report["directions"][name] = {
            "axis": axis, "span": span, "required": required, "noise": noise,
            "corner_spans": corner_spans,
            "passed": span >= required and all(value > 0 for value in corner_spans),
        }
    if not all(d["passed"] for d in report["directions"].values()):
        spans = ", ".join(f"{name}={d['span']:.6f}" for name, d in report["directions"].items())
        limits = ", ".join(f"{name}:{d['required']:.6f}" for name, d in report["directions"].items())
        raise ValueError(
            "invalid calibration mapping: degenerate, reversed or noisy anchors; "
            f"directional spans {spans}; required={limits}. "
            "Each contributing corner must also be on the correct side of center."
        )
    return CalibrationProfile(
        schema_version=1,
        base_left_iris_width=base_left_width,
        base_right_iris_width=base_right_width,
        base_yaw=base_yaw,
        k_cancel_x=config.k_cancel_x,
        mapping=mapping,
    )
