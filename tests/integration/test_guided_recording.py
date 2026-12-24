import json
from collections import Counter
from importlib.util import find_spec

import numpy as np
import pytest

from gaze_lab.contracts import Point2D
from gaze_lab.capture.guided_store import GuidedStore
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS
from gaze_lab.session.io import iter_session_observations, SessionWriter


def trial(tmp_path, *, bad=(), permanent=False, reversed_x=False, cancel=None, close_error=None,
          fail=None):
    assert find_spec("gaze_lab.capture.guided_run"), "missing guided capture"
    from gaze_lab.apps import record_guided as app
    args = app.build_parser().parse_args(["--participant","P","--session-id","Test",
        "--output",str(tmp_path),"--model",str(tmp_path/"model")])
    args.model.touch()
    stages, attempts, closed, detected = Counter(), Counter(), [], {}
    now = 0
    stage = ""
    xy = Point2D(.5,.5)
    targets = []
    class UI:
        def open(self): pass
        def show(self, point, stage_name, status, preview=None):
            nonlocal stage, xy
            xy = point
            if stage != stage_name and stage_name == "sample":
                attempts[xy] += 1
                targets.append(xy)
            stage = stage_name
            stages[stage] += 1
        def poll(self):
            if stage == cancel: return 27
            if stage == "retry" and stages["retry"] < 5: return -1
            return 32 if stage in {"ready","retry"} else -1
        def close(self):
            closed.append("ui")
            if close_error == "ui": raise RuntimeError("ui close")
    class Camera:
        width, height, fps = 64, 48, 20
        def __init__(self, index):
            if fail == "camera_open": raise RuntimeError("camera open")
        def __enter__(self): return self
        def __exit__(self,*exc):
            closed.append("camera")
            if close_error == "camera": raise RuntimeError("camera close")
        def read(self):
            nonlocal now
            if fail == "read" and stage == "sample": raise RuntimeError("camera read")
            now += 50
            if fail == "time" and now == 150: return 100, np.zeros((48,64,3),np.uint8)
            return now, np.zeros((48,64,3), np.uint8)
    class Provider:
        def __init__(self, path):
            if fail == "model_open": raise RuntimeError("model open")
        def close(self):
            closed.append("provider")
            if close_error == "provider": raise RuntimeError("provider close")
        def detect(self, frame, timestamp):
            if fail == "detect" and stage == "sample": raise RuntimeError("detect")
            assert timestamp not in detected
            detected[timestamp] = stage
            if timestamp == 50 or (stage == "sample" and xy in bad and (permanent or attempts[xy]==1)):
                return None
            pts = [Point2D(.5,.5)]*478
            pts[10],pts[152] = Point2D(.1,.1),Point2D(.9,.9)
            for eye,x in [(LEFT_IRIS,.65),(RIGHT_IRIS,.35)]:
                pts[eye.eye_corner_a],pts[eye.eye_corner_b] = Point2D(x-.10,.4),Point2D(x+.10,.4)
                pts[eye.upper_lid],pts[eye.lower_lid] = Point2D(x,.35),Point2D(x,.45)
                pts[eye.horizontal_a],pts[eye.horizontal_b] = Point2D(x-.035,.4),Point2D(x+.035,.4)
                pts[eye.center] = Point2D(x+(.5-xy.x)*(-.08 if reversed_x else .08),.4+(xy.y-.5)*.08)
            return pts
    class Writer(SessionWriter):
        def append_observation(self, **kwargs):
            if fail == "video": raise RuntimeError("video")
            super().append_observation(**kwargs)
        def close(self):
            super().close()
            closed.append("writer")
            if close_error == "writer": raise RuntimeError("writer close")
    class Store(GuidedStore):
        def record_frame(self,*args):
            if fail == "audit": raise OSError("audit")
            super().record_frame(*args)
        def publish_profile(self):
            if fail == "publish": raise OSError("publish")
            return super().publish_profile()
    result = app.run(args, camera_factory=Camera, provider_factory=Provider, writer_factory=Writer,store_factory=Store,
                     clock=lambda:now/1000, ui=UI())
    path = tmp_path / "P/Test"
    return result, path, json.loads((path/"run.json").read_text()), stages, closed, detected


@pytest.mark.parametrize("bad", [(), (Point2D(0,0),), (Point2D(.5,.5),Point2D(0,0))])
def test_real_builder_and_video_replay(tmp_path,bad):
    result,path,log,stages,closed,detected = trial(tmp_path,bad=bad)
    assert result == 0 and log["status"] == "ready_to_publish"
    assert log["info"]["seed"] == 17 and log["info"]["schema_version"] == 1
    profile = json.loads((path/"profile.json").read_text())
    assert profile["participant_alias"] == "P" and profile["calibration_session_id"] == "Test"
    assert stages["ready"] >= 2 and (not bad or stages["retry"] >= 5)
    assert len(log["checks"]) == 1+len(bad)
    expected = ["center","top_left","top_right","bottom_left","bottom_right"]
    retried = [name for name,p in zip(expected,[Point2D(.5,.5),Point2D(0,0)]) if p in bad]
    assert [a["target"] for a in log["attempts"]] == expected+retried
    assert set(closed) == {"camera","provider","writer","ui"} and closed.count("writer") == len(expected+retried)
    all_indices,all_times = [],[]
    sources = {}
    for attempt in log["attempts"]:
        rows = [json.loads(s) for s in (path/attempt["frames_path"]).read_text().splitlines()]
        obs = list(iter_session_observations(path/attempt["session_path"]))
        assert len(rows) == len(obs) == attempt["frame_count"] > 20
        assert [r["local_index"] for r in rows] == list(range(len(obs)))
        sources[attempt["id"]] = {r["global_index"] for r in rows}
        for r,o in zip(rows,obs):
            sample = r["status"]["sample"]
            assert sample["timestamp_ms"] == r["timestamp_ms"] == o.timestamp_ms
            assert sample["frame_index"] == r["global_index"]
            assert detected[o.timestamp_ms] == "sample" and o.target.name == attempt["target"]
            if attempt["target"] in retried and attempt["number"] == 1:
                assert sample["left_eye"]["validity"] == "no_face"
            all_indices.append(r["global_index"])
            all_times.append(o.timestamp_ms)
    assert all_indices == sorted(set(all_indices)) and all_times == sorted(set(all_times))
    for n,entry in enumerate(log["checks"]):
        check = json.loads((path/entry).read_text())
        assert set(check["selection"]) == set(expected)
        for name in expected:
            assert check["selection"][name] == name+("-A02" if name in retried[:n] else "-A01")
            if check["stop_reason"] == "accepted":
                selected = check["diagnostics"]["targets"][name]["selected_frame_indices"]
                assert selected and set(selected) <= sources[check["selection"][name]]


@pytest.mark.parametrize("kwargs,code,status,reason", [
    (dict(reversed_x=True),2,"quality_failed","global_failure"),
    (dict(bad=(Point2D(.5,.5),),permanent=True),2,"quality_failed","limit"),
    *[(dict(cancel=s,bad=(Point2D(0,0),)),130,"cancelled",None)
      for s in ("ready","settle","sample","checking","retry")],
    *[(dict(close_error=s),1,"error",None) for s in ("ui","provider","camera","writer")],
])
def test_failure_never_publishes(tmp_path,kwargs,code,status,reason):
    result,path,log,_,closed,_ = trial(tmp_path,**kwargs)
    assert result == code and log["status"] == status and not (path/"profile.json").exists()
    assert {"ui","provider","camera"} <= set(closed)
    if reason:
        assert json.loads((path/log["checks"][-1]).read_text())["stop_reason"] == reason
        assert len(log["attempts"]) == (7 if reason=="limit" else 5)
    if kwargs.get("close_error")=="writer": assert log["attempts"][-1]["status"]=="running"


@pytest.mark.parametrize("failure", ["model_open","camera_open","read","time","detect","video","audit","publish"])
def test_operational_errors(tmp_path,failure):
    result,path,log,_,closed,_ = trial(tmp_path,fail=failure)
    assert result == 1 and log["status"] == "error" and not (path/"profile.json").exists()
    if failure == "model_open": assert not closed
    elif failure == "camera_open": assert closed == ["provider"]
    else: assert {"camera","provider","ui"} <= set(closed)
