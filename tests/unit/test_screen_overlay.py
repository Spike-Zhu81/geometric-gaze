import numpy as np
import pytest

from gaze_lab.contracts import GazePrediction, Point2D, ValidityReason
from gaze_lab.ui.overlay import render_overlay


@pytest.mark.parametrize("mirrored", [False, True])
def test_screen_gaze_is_not_flipped_with_camera_preview(mirrored):
    prediction = GazePrediction(
        timestamp_ms=0, raw_signal=None, corrected_signal=None,
        screen_point=Point2D(0.2, 0.5), smoothed_point=Point2D(0.2, 0.5),
        latency_ms=0, left_weight=None, right_weight=None, yaw_delta=None,
        validity=ValidityReason.VALID,
    )
    canvas = render_overlay(
        np.zeros((100, 200, 3), dtype=np.uint8), prediction,
        live_fps=30, processing_fps=30, mirrored=mirrored, diagnostics=False,
    )
    assert tuple(canvas[49, 39]) == (0, 0, 255)
    assert tuple(canvas[49, 159]) == (0, 0, 0)
