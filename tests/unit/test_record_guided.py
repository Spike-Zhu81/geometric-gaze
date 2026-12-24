from pathlib import Path
from importlib.util import find_spec

import pytest


def app():
    assert find_spec("gaze_lab.apps.record_guided"), "missing guided entry point"
    from gaze_lab.apps import record_guided
    return record_guided


def test_defaults():
    args = app().build_parser().parse_args(["--participant", "P", "--session-id", "S"])
    assert (args.camera, args.output, args.model) == (0, Path("data/raw"), Path("models/face_landmarker.task"))
    assert (args.screen_width, args.screen_height) == (1280, 720)


@pytest.mark.parametrize("argv,expected", [
    ([],1), (["--participant","P","--session-id","S","--camera","bad"],1), (["--help"],0),
])
def test_main_parser_exits_without_hardware(monkeypatch,argv,expected):
    module = app()
    monkeypatch.setattr(module,"run",lambda *_:pytest.fail("started recording"))
    assert module.main(argv) == expected


def test_partial_store_initialization_reports_retained_run(tmp_path,capsys):
    module = app()
    model = tmp_path / "model"
    model.touch()
    args = module.build_parser().parse_args(["--participant","P","--session-id","S",
        "--output",str(tmp_path),"--model",str(model)])
    path = tmp_path / "P/S"
    def fail(run_path,info):
        run_path.mkdir(parents=True)
        (run_path/"partial").touch()
        raise OSError("initial manifest unavailable")
    assert module.run(args,store_factory=fail) == 1
    message = capsys.readouterr().err
    assert "保留" in message and "未完成" in message and str(path) in message
    assert (path/"partial").exists() and not (path/"profile.json").exists()


@pytest.mark.parametrize("problem", ["participant", "session_id", "screen_width", "model", "exists"])
def test_preflight_before_hardware(tmp_path, problem):
    module = app()
    args = module.build_parser().parse_args(["--participant", "P", "--session-id", "S"])
    args.output, args.model = tmp_path, tmp_path / "model"
    args.model.touch()
    run = tmp_path / "P/S"
    if problem == "exists":
        run.mkdir(parents=True)
        (run / "profile.json").write_text("keep")
    else:
        setattr(args, problem, {"participant":"..", "session_id":"a/b", "screen_width":0,
                               "model":tmp_path / "absent"}[problem])
    def forbidden(*a):
        pytest.fail("opened hardware before preflight")
    assert module.run(args, camera_factory=forbidden, provider_factory=forbidden) == 1
    if problem == "exists":
        assert (run / "profile.json").read_text() == "keep"
