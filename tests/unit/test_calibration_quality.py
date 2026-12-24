from dataclasses import replace

import pytest

from gaze_lab.calibration.build import build_profile
from gaze_lab.calibration.models import CalibrationSample, CalibrationTarget
from gaze_lab.contracts import EyeFeatures, FaceFeatures, Point2D, ValidityReason


VALUES = {
    CalibrationTarget.CENTER: (0.0, 0.0),
    CalibrationTarget.TOP_LEFT: (-0.15, -0.035),
    CalibrationTarget.TOP_RIGHT: (0.15, -0.035),
    CalibrationTarget.BOTTOM_LEFT: (-0.15, 0.035),
    CalibrationTarget.BOTTOM_RIGHT: (0.15, 0.035),
}


def samples(*, count=80, change=None):
    result = []
    for target, (x, y) in VALUES.items():
        for i in range(count):
            dx, dy = change(target, i) if change else (0.0, 0.0)
            noise = 0.001 if i % 2 else -0.001
            eye = EyeFeatures(x + dx + noise, y + dy + noise, 20.0, 0.3)
            result.append(CalibrationSample(
                target, eye, eye, FaceFeatures(Point2D(0.5, 0.5), 0.6, 0.6, 0.0)
            ))
    return result


def test_small_but_low_noise_vertical_range_is_accepted_and_audited():
    report = {}
    profile = build_profile(samples(), diagnostics=report)
    assert profile.mapping.top == pytest.approx(-0.035)
    assert report['status'] == 'accepted'
    assert report['directions']['top']['required'] < 0.035
    assert report['targets']['center']['selected_count'] == 80


def test_transient_excursion_selects_longest_representative_contiguous_segment():
    data = samples(change=lambda t, i: (
        (0.2 if 48 <= i < 60 else 0.0, 0.0)
        if t == CalibrationTarget.BOTTOM_LEFT else (0.0, 0.0)
    ))
    report = {}
    profile = build_profile(data, diagnostics=report)
    target = report['targets']['bottom_left']
    assert target['selected_count'] == 48
    assert len(target['excluded_frame_indices']) == 32
    assert profile.mapping.left == pytest.approx(-0.15)


@pytest.mark.parametrize('mode', ['drift', 'noise', 'two_plateaus'])
def test_no_stable_representative_interval_is_rejected(mode):
    def change(target, i):
        if target != CalibrationTarget.BOTTOM_LEFT:
            return (0.0, 0.0)
        dx = {'drift': i * 0.004, 'noise': 0.2 if i % 2 else -0.2,
              'two_plateaus': 0.2 if i >= 40 else -0.2}[mode]
        return dx, 0.0
    report = {}
    with pytest.raises(ValueError, match='unstable calibration target'):
        build_profile(samples(change=change), diagnostics=report)
    assert report['status'] == 'rejected'
    assert report['targets']['bottom_left']['selected_count'] == 0


def test_noise_aware_gate_rejects_small_range_despite_absolute_floor():
    data = samples(change=lambda t, i: (0.0, 0.014 if i % 2 else -0.014))
    report = {}
    with pytest.raises(ValueError, match='invalid calibration mapping'):
        build_profile(data, diagnostics=report)
    assert report['directions']['top']['required'] > 0.035


def test_one_reversed_corner_cannot_be_hidden_by_corner_average():
    data = samples(change=lambda t, i: (0.0, 0.05) if t == CalibrationTarget.TOP_LEFT else (0.0, 0.0))
    with pytest.raises(ValueError, match='invalid calibration mapping'):
        build_profile(data)


def test_timestamp_duration_and_missing_frame_gaps_are_enforced():
    data = samples(count=20)
    timed = [replace(s, timestamp_ms=i * 10, frame_index=i) for i, s in enumerate(data)]
    with pytest.raises(ValueError, match='unstable calibration target'):
        build_profile(timed)
    data = samples(count=60)
    timed = [replace(s, timestamp_ms=i * 50, frame_index=i * 2) for i, s in enumerate(data)]
    with pytest.raises(ValueError, match='unstable calibration target'):
        build_profile(timed)


def test_invalid_frames_count_toward_minimum_coverage():
    data = samples()
    invalid = EyeFeatures(0, 0, 0, 0, ValidityReason.NO_FACE)
    data = [replace(s, left_eye=invalid) if i % 80 >= 25 else s
            for i, s in enumerate(data)]
    with pytest.raises(ValueError, match='unstable calibration target'):
        build_profile(data)


def test_diagnostics_survive_missing_target_failure():
    report = {}
    with pytest.raises(ValueError, match='missing calibration target'):
        build_profile([s for s in samples() if s.target != CalibrationTarget.CENTER], diagnostics=report)
    assert report['status'] == 'rejected'
    assert 'center' in report['error']
