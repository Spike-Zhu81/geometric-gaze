from argparse import Namespace

import numpy as np

from gaze_lab.apps import demo
from gaze_lab.calibration.io import save_profile
from gaze_lab.calibration.models import CalibrationProfile, MappingReferences
from gaze_lab.contracts import Point2D


def test_demo_uses_profile_canvas_and_handles_pause_exit_without_camera(tmp_path, monkeypatch):
    profile_path = tmp_path / 'profile.json'
    save_profile(CalibrationProfile(1, 40, 40, 0, 0.8,
        MappingReferences(Point2D(0, 0), -1, 1, -1, 1),
        screen_width_px=1280, screen_height_px=720), profile_path)
    events, canvases = [], []

    class Camera:
        width, height = 640, 480
        def __enter__(self):
            self.count = 0
            return self
        def read(self):
            self.count += 1
            events.append('read')
            return self.count * 33, np.zeros((480, 640, 3), dtype=np.uint8)
        def __exit__(self, *args):
            events.append('camera_closed')

    class Provider:
        def detect(self, frame, time):
            return None
        def close(self):
            events.append('provider_closed')

    monkeypatch.setattr(demo, 'Camera', lambda index: Camera())
    monkeypatch.setattr(demo, 'MediaPipeLandmarkProvider', lambda path: Provider())
    monkeypatch.setattr(demo.cv2, 'namedWindow', lambda *args: events.append(args))
    monkeypatch.setattr(demo.cv2, 'setWindowProperty', lambda *args: events.append(args))
    monkeypatch.setattr(demo.cv2, 'imshow', lambda name, image: canvases.append(image))
    keys = iter([ord('1'), ord('p'), ord(' '), ord(' '), ord('q')])
    monkeypatch.setattr(demo.cv2, 'waitKey', lambda delay: next(keys))
    monkeypatch.setattr(demo.cv2, 'destroyAllWindows', lambda: events.append('windows_closed'))
    assert demo.run(Namespace(profile=profile_path, model=tmp_path/'model.task', camera=0)) == 0
    assert len(canvases) == 5
    assert all(image.shape == (720, 1280, 3) for image in canvases)
    assert events.count('read') == 4
    assert ('gaze-demo', demo.cv2.WND_PROP_FULLSCREEN, demo.cv2.WINDOW_FULLSCREEN) in events
    assert events[-3:] == ['camera_closed', 'provider_closed', 'windows_closed']
