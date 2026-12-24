"""One complete current segment per target; no pooling or reindexing."""
from gaze_lab.calibration.build import build_profile
from gaze_lab.calibration.models import CalibrationSample, CalibrationTarget
from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import EyeFeatures, FaceFeatures, Point2D, ValidityReason
from gaze_lab.features.eyes import extract_eye_features
from gaze_lab.features.face import extract_face_features
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS, NOSE_TIP_INDEX


def sample_from_points(points, frame_size, target, timestamp_ms, frame_index):
    target = CalibrationTarget(target)
    if points is None:
        left = right = EyeFeatures(0, 0, 0, 0, ValidityReason.NO_FACE)
        face = FaceFeatures(Point2D(0, 0), 0, 0, 0)
    else:
        try:
            left = extract_eye_features(points, LEFT_IRIS, frame_size)
            right = extract_eye_features(points, RIGHT_IRIS, frame_size)
            if ValidityReason.MISSING_LANDMARKS in (left.validity, right.validity):
                raise ValueError("incomplete iris landmarks")
            face = extract_face_features(points, nose_index=NOSE_TIP_INDEX, frame_size=frame_size)
        except (IndexError, AttributeError, TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"invalid landmarks at frame {frame_index}: {exc}") from exc
    return CalibrationSample(target, left, right, face, timestamp_ms, frame_index)


def _state(detail, minimum):
    if isinstance(detail.get("valid_count"), int) and detail["valid_count"] < minimum:
        return "insufficient"
    if {"valid_frames", "raw", "minimum_selected_count"} <= detail.keys():
        selected = detail.get("selected_frame_indices")
        if selected == [] and detail.get("selected_count") == 0 and detail.get("error"):
            return "unstable"
        if selected and len(selected) == detail.get("selected_count") and detail.get("selected"):
            return "passed"
    return "unchecked"


def assess_candidates(candidates, counts, *, builder=build_profile):
    """Use structured quality evidence, never exception messages, to permit retries."""
    samples = []
    for target in CalibrationTarget:
        chunk = candidates.get(target, ())
        if any(s.target != target or type(s.frame_index) is not int or
               type(s.timestamp_ms) is not int for s in chunk):
            raise ValueError("invalid segment source")
        if any(a.frame_index >= b.frame_index for a,b in zip(chunk,chunk[1:])):
            raise ValueError("nonmonotonic segment source")
        samples.extend(chunk)
    samples.sort(key=lambda s: s.frame_index)
    if any(a.frame_index == b.frame_index or a.timestamp_ms >= b.timestamp_ms
           for a,b in zip(samples,samples[1:])):
        raise ValueError("duplicate or nonmonotonic capture source")
    report = {}
    try:
        profile = builder(samples, diagnostics=report)
    except ValueError as exc:
        if report.get("status") == "accepted":
            raise
        report.setdefault("error", str(exc))
        profile = None
    minimum = report.get("config", {}).get("min_calibration_samples",
                                          AlgorithmConfig().min_calibration_samples)
    states = {t: _state(report.get("targets", {}).get(t.value, {}), minimum)
              for t in CalibrationTarget}
    failed = [t for t in CalibrationTarget if states[t] in ("insufficient","unstable")]
    next_target = None
    reason = "unattributed_failure"
    if report.get("status") == "accepted":
        if profile is None:
            raise ValueError("accepted without a calibration profile")
        reason = "accepted"
    elif report.get("status") == "rejected":
        if any(d.get("passed") is False for d in report.get("directions", {}).values()):
            reason = "global_failure"
        # Counts for all targets are populated before the first early return.
        # A stability failure, on the other hand, is only the cause of rejection
        # if the stability loop completed (it may have aborted later on pose).
        elif failed and ("insufficient" in states.values() or "unchecked" not in states.values()):
            if any(counts[t] >= 3 for t in failed):
                reason = "limit"
            else:
                reason, next_target = "retry", failed[0]
    return dict(profile=profile if reason == "accepted" else None, diagnostics=report,
                states=states, next_target=next_target, stop_reason=reason)
