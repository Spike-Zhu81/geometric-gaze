import importlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pytest

from gaze_lab.contracts import Point2D
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS
from gaze_lab.session.io import iter_session_observations


def modules():
    assert importlib.util.find_spec('gaze_lab.apps.record_pair'), 'paired CLI not implemented'
    return importlib.import_module('gaze_lab.apps.record_pair'), importlib.import_module('gaze_lab.capture.pair_run')


def harness(tmp_path, monkeypatch, *, cancel_stage=None, error_stage=None, shifted=False, no_face=False):
    app, runtime = modules()
    model = tmp_path/'model.task'; model.write_bytes(b'test dependency replaced')
    args=app.build_parser().parse_args(['--participant','P01','--session-id','Test',
        '--output',str(tmp_path/'raw'),'--model',str(model),'--camera','0','--seed','17',
        '--screen-width','320','--screen-height','240','--settle-ms','200',
        '--calibration-target-ms','400','--evaluation-target-ms','400'])
    state=dict(time=0,stage='',opened=0,closed=0,provider_closed=0,windows=0,destroyed=0,delays=[])
    class Camera:
        width,height,fps=64,48,10
        def __init__(self,index):state['opened']+=1
        def __enter__(self):return self
        def __exit__(self,*exc):state['closed']+=1
        def read(self):
            if error_stage and state['stage']==error_stage:raise RuntimeError('simulated camera failure')
            state['time']+=.1
            return round(state['time']*1000),np.zeros((48,64,3),np.uint8)
    class Provider:
        def __init__(self,path):pass
        def detect(self,frame,timestamp):
            if no_face:return None
            shift=.05 if shifted and state['stage'].startswith(('calibration','evaluation')) else 0
            points=[Point2D(.5+shift,.5)]*478
            points[10]=Point2D(.3+shift,.2);points[152]=Point2D(.7+shift,.8)
            for eye,x in [(LEFT_IRIS,.6),(RIGHT_IRIS,.4)]:
                points[eye.eye_corner_a]=Point2D(x-.05+shift,.4)
                points[eye.eye_corner_b]=Point2D(x+.05+shift,.4)
            return tuple(points)
        def close(self):state['provider_closed']+=1
    original=runtime.render_recording
    def render(*a,**kw):
        state['stage']=kw['stage']
        return original(*a,**kw)
    def poll(delay):
        state['delays'].append(delay)
        if state['stage']==cancel_stage:return 27
        return ord(' ') if state['stage']=='ready' else -1
    monkeypatch.setattr(runtime,'render_recording',render)
    monkeypatch.setattr(runtime.cv2,'namedWindow',lambda *a:state.update(windows=state['windows']+1))
    monkeypatch.setattr(runtime.cv2,'setWindowProperty',lambda *a:None)
    monkeypatch.setattr(runtime.cv2,'imshow',lambda *a:None)
    monkeypatch.setattr(runtime.cv2,'waitKey',poll)
    monkeypatch.setattr(runtime.cv2,'destroyWindow',lambda *a:state.update(destroyed=state['destroyed']+1))
    execute=lambda:app.run(args,camera_factory=Camera,provider_factory=Provider,clock=lambda:state['time'])
    return args,state,execute


@pytest.mark.parametrize('shifted',[False,True])
def test_pair_preserves_all_samples_and_separate_sessions(tmp_path,monkeypatch,shifted):
    args,state,execute=harness(tmp_path,monkeypatch,shifted=shifted)
    assert execute()==0
    base=args.output/'P01'
    all_rows=[]
    for suffix,count in [('CAL',5),('EVAL',27)]:
        session=base/f'Test-{suffix}'
        obs=list(iter_session_observations(session))
        assert len({(o.target.name,o.target.repetition) for o in obs})==count
        all_rows.extend((session.name,o.timestamp_ms) for o in obs)
    log=json.loads((base/'Test-CAL/capture_run.json').read_text())
    events=[json.loads(x) for x in (base/'Test-CAL/capture_events.jsonl').read_text().splitlines()]
    frames=[json.loads(x) for x in (base/'Test-CAL/capture_frames.jsonl').read_text().splitlines()]
    assert log['status']=='completed'
    assert log['sessions']['calibration']['status']=='completed'
    assert log['sessions']['evaluation']['status']=='completed'
    assert all_rows==[(r['session_id'],r['timestamp_ms']) for r in frames]
    assert sum(e['event']=='target_requested' for e in events)==32
    assert sum(e['event']=='sample_started' for e in events)==32
    if shifted:assert any(r['consistency']['state']=='move_back' for r in frames)
    for name in ('opened','closed','provider_closed','windows','destroyed'):assert state[name]==1
    assert set(state['delays'])=={1}


@pytest.mark.parametrize('stage',['calibration:wait','calibration:sample','transition','evaluation:sample'])
def test_cancel_preserves_partial_data_and_marks_run_cancelled(tmp_path,monkeypatch,stage):
    args,state,execute=harness(tmp_path,monkeypatch,cancel_stage=stage)
    assert execute()==130
    log=json.loads((args.output/'P01/Test-CAL/capture_run.json').read_text())
    assert log['status']=='cancelled'
    assert log['sessions']['evaluation']['status']!='completed'
    assert state['closed']==state['provider_closed']==state['destroyed']==1


def test_second_stage_error_marks_incomplete_and_closes_resources(tmp_path,monkeypatch):
    args,state,execute=harness(tmp_path,monkeypatch,error_stage='evaluation:sample')
    assert execute()==1
    log=json.loads((args.output/'P01/Test-CAL/capture_run.json').read_text())
    assert log['status']=='error'
    assert log['sessions']['calibration']['status']=='completed'
    assert log['sessions']['evaluation']['status']=='error'
    assert state['closed']==state['provider_closed']==state['destroyed']==1


def test_existing_evaluation_path_refused_before_camera_open(tmp_path,monkeypatch):
    args,state,execute=harness(tmp_path,monkeypatch)
    old=args.output/'P01/Test-EVAL';old.mkdir(parents=True)
    marker=old/'keep.txt';marker.write_text('keep')
    assert execute()==1
    assert state['opened']==0 and marker.read_text()=='keep'
    assert not (args.output/'P01/Test-CAL').exists()


def test_baseline_timeout_does_not_create_recordings(tmp_path,monkeypatch):
    args,state,execute=harness(tmp_path,monkeypatch,no_face=True)
    assert execute()==1
    assert not (args.output/'P01/Test-CAL').exists()
    assert state['time']>=30
    assert state['closed']==state['provider_closed']==1


def test_ready_cancel_does_not_create_recordings(tmp_path,monkeypatch):
    args,state,execute=harness(tmp_path,monkeypatch,cancel_stage='ready')
    assert execute()==130
    assert not (args.output/'P01/Test-CAL').exists()
    assert state['closed']==state['provider_closed']==1


def test_missing_model_is_reported_before_camera(tmp_path,monkeypatch):
    args,state,execute=harness(tmp_path,monkeypatch)
    args.model=tmp_path/'absent.task'
    assert execute()==1
    assert state['opened']==0


def test_pair_help_exposes_separate_sampling_durations(capsys):
    app,_=modules()
    with pytest.raises(SystemExit) as error:app.build_parser().parse_args(['--help'])
    assert error.value.code==0
    assert '--calibration-target-ms' in capsys.readouterr().out


@pytest.mark.parametrize('filename',['capture_events.jsonl','capture_frames.jsonl'])
def test_journal_initialization_failure_marks_error_and_releases_camera(tmp_path,monkeypatch,filename):
    args,state,execute=harness(tmp_path,monkeypatch)
    original=Path.open
    def fail_open(path,*a,**kw):
        if path.name==filename:raise OSError('simulated log creation failure')
        return original(path,*a,**kw)
    monkeypatch.setattr(Path,'open',fail_open)
    assert execute()==1
    log=json.loads((args.output/'P01/Test-CAL/capture_run.json').read_text())
    assert log['status']=='error'
    assert state['closed']==state['provider_closed']==state['destroyed']==1
