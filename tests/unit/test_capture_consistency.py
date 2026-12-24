import importlib
from dataclasses import replace

import pytest


def module():
    assert importlib.util.find_spec('gaze_lab.capture.consistency'), 'consistency monitor not implemented'
    return importlib.import_module('gaze_lab.capture.consistency')


@pytest.mark.parametrize('field,value', [('eye_x',.53),('eye_y',.43),('width',.21),('height',.42)])
def test_warns_only_after_sustained_position_or_scale_change(field, value):
    m=module();base=m.Position(.5,.4,.2,.4);monitor=m.ConsistencyMonitor(base)
    shifted=replace(base,**{field:value})
    assert monitor.update(shifted,0)['state']=='checking'
    assert monitor.update(shifted,499)['state']=='checking'
    assert monitor.update(shifted,500)['state']=='move_back'
    assert monitor.update(base,600)['state']=='move_back'
    assert monitor.update(base,1100)['state']=='ok'
    assert monitor.baseline==base


def test_missing_face_requires_fresh_confirmation_and_short_spikes_do_not_warn():
    m=module();base=m.Position(.5,.4,.2,.4);monitor=m.ConsistencyMonitor(base)
    assert monitor.update(base,0)['state']=='checking'
    assert monitor.update(base,500)['state']=='ok'
    assert monitor.update(replace(base,eye_x=.55),600)['state']=='ok'
    assert monitor.update(base,700)['state']=='ok'
    assert monitor.update(None,800)['state']=='unknown'
    assert monitor.update(base,900)['state']=='checking'
    assert monitor.update(base,1400)['state']=='ok'


def test_baseline_is_median_and_invalid_positions_rejected():
    m=module();base=m.Position(.5,.4,.2,.4)
    assert m.median_position([base,base,m.Position(.8,.9,.3,.6)])==base
    with pytest.raises(ValueError):m.Position(.5,.4,0,.4)
    with pytest.raises(ValueError):m.Position(float('nan'),.4,.2,.4)
    with pytest.raises(ValueError):m.median_position([])


def test_extraction_missing_or_degenerate_geometry_is_unknown():
    m=module()
    from gaze_lab.contracts import FrameSize, Point2D
    assert m.position_from_landmarks(None,FrameSize(640,480)) is None
    assert m.position_from_landmarks([Point2D(.5,.5)]*478,FrameSize(640,480)) is None
