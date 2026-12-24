import json

import numpy as np
import pytest

from gaze_lab.apps.calibrate import calibrate_session
from gaze_lab.calibration.io import load_profile
from gaze_lab.contracts import FrameSize, Point2D
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS
from gaze_lab.session.io import SessionWriter
from gaze_lab.session.models import SessionKind, SessionMetadata
from gaze_lab.session.targets import build_schedule


def make_session(tmp_path, missing=False):
    metadata = SessionMetadata(1, 'P01', 'test-cal', SessionKind.CALIBRATION,
                               '2026-11-10T00:00:00+09:00', 1280, 720, 7)
    points_by_time = {}
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    with SessionWriter(tmp_path, metadata, frame_size=FrameSize(100, 100), fps=20) as writer:
        for target in build_schedule(SessionKind.CALIBRATION, repetitions=1, seed=7):
            dx = (0.5 - target.normalized.x) * 0.04
            dy = (target.normalized.y - 0.5) * 0.04
            points = [Point2D(0.5, 0.5) for _ in range(478)]
            points[100], points[200] = Point2D(0.2, 0.2), Point2D(0.8, 0.8)
            for eye in (LEFT_IRIS, RIGHT_IRIS):
                points[eye.center] = Point2D(0.5 + dx, 0.5 + dy)
                points[eye.horizontal_a] = Point2D(0.48 + dx, 0.5 + dy)
                points[eye.horizontal_b] = Point2D(0.52 + dx, 0.5 + dy)
                points[eye.vertical_a] = Point2D(0.5 + dx, 0.48 + dy)
                points[eye.vertical_b] = Point2D(0.5 + dx, 0.52 + dy)
                points[eye.upper_lid], points[eye.lower_lid] = Point2D(0.5, 0.46), Point2D(0.5, 0.54)
                points[eye.eye_corner_a], points[eye.eye_corner_b] = Point2D(0.4, 0.5), Point2D(0.6, 0.5)
            points[300] = points[301] = Point2D(0.5 - 5 * dx, 0.5 - 5 * dy)
            for i in range(30):
                time = 100 + len(points_by_time) * 50
                points_by_time[time] = None if missing and i % 2 else tuple(points)
                writer.append_observation(timestamp_ms=time, target=target, frame_bgr=frame)
        session = writer.session_path

    class Provider:
        def detect(self, frame_bgr, timestamp_ms):
            return points_by_time[timestamp_ms]

    return session, Provider()


def test_calibration_writes_time_aware_report_and_loadable_profile(tmp_path):
    session, provider = make_session(tmp_path)
    profile = tmp_path / 'profiles' / 'P01.json'
    calibrate_session(session, profile, provider)
    assert load_profile(profile).participant_alias == 'P01'
    report = json.loads(profile.with_suffix('.quality.json').read_text())
    assert report['status'] == 'accepted'
    assert report['session_id'] == 'test-cal'
    assert report['targets']['center']['duration_ms'] == 1450
    assert report['targets']['center']['selected_frame_indices'] == list(range(30))


def test_rejected_calibration_writes_audit_without_creating_profile(tmp_path):
    session, provider = make_session(tmp_path, missing=True)
    profile = tmp_path / 'profiles' / 'P01.json'
    with pytest.raises(ValueError):
        calibrate_session(session, profile, provider)
    assert not profile.exists()
    report = json.loads(profile.with_suffix('.quality.json').read_text())
    assert report['status'] == 'rejected'
    assert report['targets']['center']['total_count'] == 30
    assert report['targets']['center']['invalid_frame_indices'] == list(range(1, 30, 2))
