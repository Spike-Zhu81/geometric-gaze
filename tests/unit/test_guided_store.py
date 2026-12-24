import json

import pytest
from gaze_lab.calibration.io import load_profile
from gaze_lab.calibration.models import CalibrationProfile, CalibrationTarget as T, MappingReferences
from gaze_lab.contracts import Point2D


def make(tmp_path):
    from gaze_lab.capture.guided_store import GuidedStore
    return GuidedStore(tmp_path/'run', {'participant_alias':'p'})


def profile():
    return CalibrationProfile(1,10,10,0,1, MappingReferences(Point2D(0,0),-1,1,-1,1))


def test_exclusive_run_and_audit(tmp_path):
    s = make(tmp_path)
    with pytest.raises(FileExistsError):
        make(tmp_path)
    a = s.begin_attempt(T.CENTER,1)
    assert a == 'center-A01'
    s.record_frame(a,0,10,105,'no_face')
    session = s.attempts_root/'p'/a
    session.mkdir(parents=True)
    s.finish_attempt(a,1,session)
    selection = {'center':a}
    check = dict(profile=object(), diagnostics={'status':'rejected'}, states={}, next_target=None,
                 stop_reason='unattributed_failure')
    for _ in range(2):
        s.record_check(check,selection)
    manifest = json.loads((s.path/'run.json').read_text())
    assert manifest['selection'] == selection and len(set(manifest['checks'])) == 2
    for name in manifest['checks']:
        assert json.loads((s.path/name).read_text())['selection'] == selection
    row = json.loads((s.path/manifest['attempts'][0]['frames_path']).read_text())
    assert (row['local_index'],row['global_index'],row['timestamp_ms'],row['status']) == (0,10,105,'no_face')


@pytest.mark.parametrize('race',[True,False])
def test_publish_last_no_clobber(tmp_path,race):
    s = make(tmp_path)
    staged = s.prepare_profile(profile())
    dest = s.path/'profile.json'
    assert staged.exists() and not dest.exists()
    with pytest.raises(RuntimeError):
        s.publish_profile()
    s.set_status('ready_to_publish')
    if race:
        dest.write_text('other')
        with pytest.raises(FileExistsError):
            s.publish_profile()
        assert dest.read_text() == 'other'
    else:
        assert load_profile(s.publish_profile()) == profile()


def test_invalid_attempt_and_stage_or_status_failure(tmp_path):
    s = make(tmp_path)
    for target,n in [('../bad',1),(T.CENTER,0),(T.CENTER,4)]:
        with pytest.raises(ValueError):
            s.begin_attempt(target,n)
    a = s.begin_attempt(T.CENTER,1)
    with pytest.raises(ValueError):
        s.finish_attempt(a,0,tmp_path)
    with pytest.raises((ValueError,AttributeError)):
        s.prepare_profile(object())
    s.prepare_profile(profile())
    with pytest.raises(TypeError):
        s.set_status('ready_to_publish', object())
    with pytest.raises(RuntimeError):
        s.publish_profile()
    assert not (s.path/'profile.json').exists()


@pytest.mark.parametrize("invalid", [True, 1.0])
def test_finish_requires_integer_and_preserves_active_attempt(tmp_path, invalid):
    s = make(tmp_path)
    a = s.begin_attempt(T.CENTER, 1)
    session = s.attempts_root / "p" / a
    session.mkdir(parents=True)
    s.record_frame(a, 0, 3, 100, {})
    with pytest.raises(ValueError):
        s.finish_attempt(a, invalid, session)
    s.finish_attempt(a, 1, session)
