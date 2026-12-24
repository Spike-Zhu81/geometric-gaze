from dataclasses import replace

import numpy as np
import pytest

from gaze_lab.contracts import FrameSize, GazePrediction, Point2D, ValidityReason
from gaze_lab.ui import screen


def prediction(valid=True):
    return GazePrediction(1, None, None, Point2D(0.3, 0.8), Point2D(0.3, 0.8),
                          10, 0.5, 0.5, 0, ValidityReason.VALID if valid else ValidityReason.NO_FACE)


@pytest.mark.parametrize('camera_shape', [(480, 640, 3), (720, 1280, 3)])
def test_gaze_uses_calibration_canvas_not_camera_size(camera_shape):
    canvas = screen.render_screen(
        np.zeros(camera_shape, dtype=np.uint8), prediction(), FrameSize(1280, 720),
        screen.DemoState(preview=False, diagnostics=False), live_fps=30, processing_fps=60,
    )
    assert canvas.shape == (720, 1280, 3)
    assert tuple(canvas[int(0.8 * 719), int(0.3 * 1279)]) == (0, 0, 255)
    # No horizontal mirroring of screen coordinates.
    assert tuple(canvas[int(0.8 * 719), int(0.7 * 1279)]) != (0, 0, 255)


def test_invalid_held_gaze_is_grey_and_missing_gaze_is_not_drawn():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    state = screen.DemoState(preview=False, diagnostics=False)
    invalid = replace(prediction(False), screen_point=None, smoothed_point=None)
    canvas = screen.render_screen(frame, invalid, FrameSize(1280, 720), state,
                                  live_fps=30, processing_fps=60, gaze_point=Point2D(0.3, 0.8))
    pixel = canvas[int(0.8 * 719), int(0.3 * 1279)]
    assert pixel[0] == pixel[1] == pixel[2]
    absent = screen.render_screen(frame, invalid, FrameSize(1280, 720), state,
                                  live_fps=30, processing_fps=60)
    assert not np.array_equal(canvas, absent)


def test_keys_select_grid_target_preview_pause_and_exit():
    state = screen.DemoState()
    assert state.target_index == 4
    assert screen.TARGETS[4] == Point2D(0.5, 0.5)
    for key in range(1, 10):
        assert state.handle_key(ord(str(key))) is None
        assert state.target_index == key - 1
    state.handle_key(ord('p'))
    assert not state.preview
    state.handle_key(ord('d'))
    assert not state.diagnostics
    state.handle_key(ord(' '))
    assert state.paused
    assert state.handle_key(ord('Q')) == 'quit'
    assert state.handle_key(27) == 'quit'
    assert state.handle_key(ord('r')) == 'recalibrate'


def test_active_reference_is_drawn_in_screen_coordinates():
    state = screen.DemoState(target_index=2, preview=False, diagnostics=False)
    blank = replace(prediction(False), screen_point=None, smoothed_point=None)
    canvas = screen.render_screen(np.zeros((480, 640, 3), dtype=np.uint8), blank,
                                  FrameSize(1280, 720), state, live_fps=0, processing_fps=0)
    x, y = int(0.9*1279), int(0.1*719)
    assert tuple(canvas[y, x]) == screen.TARGET_COLOR
