import importlib

import numpy as np

from gaze_lab.contracts import Point2D


def test_status_and_preview_do_not_cover_fixation_target():
    assert importlib.util.find_spec('gaze_lab.ui.recording'), 'recording renderer not implemented'
    from gaze_lab.ui.recording import render_recording
    for p in [Point2D(x,y) for x in (0,.5,1) for y in (0,.5,1)]:
        canvas=render_recording(1280,720,p,stage='calibration:sample',status={'state':'move_back'})
        assert canvas.shape==(720,1280,3)
        assert tuple(canvas[int(p.y*719),int(p.x*1279)])==(30,30,220)
    ready=render_recording(1280,720,Point2D(.5,.5),stage='ready',status={'state':'unknown'},preview=np.zeros((48,64,3),np.uint8))
    assert ready.shape==(720,1280,3)
