from dataclasses import replace

import pytest

from gaze_lab.calibration.models import CalibrationTarget as T, CalibrationSample
from gaze_lab.contracts import EyeFeatures, FaceFeatures, FrameSize, Point2D, ValidityReason


def segments():
    result = {}
    for n, (t, (x, y)) in enumerate(zip(T, [(0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)])):
        eye = EyeFeatures(x, y, 10, .3)
        face = FaceFeatures(Point2D(.5, .5), .4, .6, 0)
        result[t] = [CalibrationSample(t, eye, eye, face, 50*(100*n+i), 100*n+i)
                     for i in range(25)]
    return result


def test_real_build_and_latest_segments():
    from gaze_lab.capture.guided_quality import assess_candidates
    from gaze_lab.calibration.build import build_profile
    candidates = segments()
    counts = dict.fromkeys(T, 1)
    candidates[T.CENTER] = [replace(s, frame_index=s.frame_index+500,
                                    timestamp_ms=s.timestamp_ms+25000) for s in candidates[T.CENTER]]
    counts[T.CENTER] = 2
    def builder(samples, *, diagnostics):
        assert samples == sorted(sum(candidates.values(), []), key=lambda s: s.frame_index)
        return build_profile(samples, diagnostics=diagnostics)
    result = assess_candidates(candidates, counts, builder=builder)
    assert result['stop_reason'] == 'accepted' and result['profile'] is not None


def test_order_limit_and_unchecked():
    from gaze_lab.capture.guided_quality import assess_candidates
    candidates = segments()
    candidates[T.BOTTOM_RIGHT] = candidates[T.TOP_LEFT] = []
    counts = dict.fromkeys(T, 1)
    result = assess_candidates(candidates, counts)
    assert result['next_target'] is T.TOP_LEFT and result['states'][T.CENTER] == 'unchecked'
    counts[T.TOP_LEFT] = 3
    result = assess_candidates(candidates, counts)
    assert result['stop_reason'] == 'limit' and result['next_target'] is None


@pytest.mark.parametrize('complete,direction,reason', [(False,False,'unattributed_failure'),
                         (True,False,'retry'), (False,True,'global_failure')])
def test_structured_failure_only(complete, direction, reason):
    from gaze_lab.capture.guided_quality import assess_candidates
    def builder(samples, *, diagnostics):
        detail = dict(valid_count=25, selected_count=0, error='arbitrary')
        if complete:
            detail.update(valid_frames=[{}]*25, raw={}, minimum_selected_count=20,
                          selected_frame_indices=[])
        checked = {t.value: dict(valid_count=25,valid_frames=[{}]*25,raw={},
                       minimum_selected_count=20,selected_count=25,selected_frame_indices=list(range(25)),
                       selected={'x':{},'y':{}}) for t in T} if complete else {}
        diagnostics.update(status='rejected', targets={**checked,T.TOP_LEFT.value:detail},
                           directions={'left':{'passed':False}} if direction else {})
        raise ValueError('unstable calibration target: center')
    result = assess_candidates(segments(), dict.fromkeys(T, 1), builder=builder)
    assert result['stop_reason'] == reason and result['profile'] is None


def test_no_face_and_malformed():
    from gaze_lab.capture.guided_quality import sample_from_points
    args = FrameSize(640,480), T.CENTER, 123, 42
    s = sample_from_points(None, *args)
    assert (s.frame_index,s.timestamp_ms,s.left_eye.validity) == (42,123,ValidityReason.NO_FACE)
    with pytest.raises(ValueError):
        sample_from_points([], *args)


def test_impossible_acceptance():
    from gaze_lab.capture.guided_quality import assess_candidates
    def builder(samples, *, diagnostics):
        diagnostics.update(status='accepted')
    with pytest.raises(ValueError):
        assess_candidates(segments(), dict.fromkeys(T,1), builder=builder)


def test_pose_abort_after_an_unstable_target_is_not_a_retry():
    from gaze_lab.capture.guided_quality import assess_candidates
    candidates = segments()
    # Center cannot satisfy duration; roll aborts the very next target before
    # all stability checks finish. A retry must not mask this fatal condition.
    candidates[T.CENTER] = [replace(s,timestamp_ms=i) for i,s in enumerate(candidates[T.CENTER])]
    candidates[T.TOP_LEFT] = [replace(s,face=replace(s.face,roll_radians=1))
                              for s in candidates[T.TOP_LEFT]]
    result = assess_candidates(candidates,dict.fromkeys(T,1))
    assert result["stop_reason"] == "unattributed_failure" and result["next_target"] is None
