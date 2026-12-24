from collections import Counter
from dataclasses import asdict
from importlib import import_module, util
import json

import pytest

from gaze_lab.apps import record_pair
from gaze_lab.capture import pair_run
from gaze_lab.contracts import Point2D
from gaze_lab.session.io import iter_session_observations
from gaze_lab.session.models import ScreenTarget, SessionKind
from gaze_lab.session.targets import build_schedule
from test_pair_recording import harness


def upper_app():
    name = 'gaze_lab.apps.record_upper'
    assert util.find_spec(name) is not None, 'upper diagnostic CLI is missing'
    return import_module(name)


def simulated_setup(tmp_path, monkeypatch, **options):
    tmp_path.mkdir(exist_ok=True)
    args, state, execute = harness(tmp_path, monkeypatch, **options)
    # Reuse the existing harness's injected hardware factories and clock.
    # Restore the real app before starting any recording or exercising its CLI.
    dependencies = {}
    with monkeypatch.context() as setup:
        setup.setattr(record_pair, 'run', lambda args, **kwargs: dependencies.update(kwargs))
        execute()
    return args, state, dependencies


def read_log_rows(directory, filename):
    return [json.loads(line) for line in (directory / filename).read_text().splitlines()]


def resource_counts(state):
    return tuple(state[key] for key in ('opened', 'closed', 'provider_closed', 'windows', 'destroyed'))


def test_upper_recording_preserves_order_indices_and_all_warned_frames(tmp_path, monkeypatch):
    app = upper_app()
    counts = []
    for shifted in (False, True):
        with monkeypatch.context() as setup:
            args, state, dependencies = simulated_setup(tmp_path / str(shifted), setup, shifted=shifted)
            assert app.run(args, **dependencies) == 0

        from gaze_lab.session.upper_schedule import build_upper_schedule

        base = args.output / args.participant
        cal_path, eval_path = (base / f'{args.session_id}-{suffix}' for suffix in ('CAL', 'EVAL'))
        scheduled = build_upper_schedule(seed=args.seed)
        cal_scheduled = build_schedule(SessionKind.CALIBRATION, repetitions=1, seed=args.seed)
        cal, evaluation = [list(iter_session_observations(path)) for path in (cal_path, eval_path)]
        assert tuple(dict.fromkeys(row.target for row in cal)) == cal_scheduled
        assert tuple(dict.fromkeys(row.target for row in evaluation)) == scheduled
        assert len(cal_scheduled) == 5 and len(scheduled) == 19
        counts.append(Counter(row.target for row in cal + evaluation))
        log = json.loads((cal_path / 'capture_run.json').read_text())
        assert log['status'] == 'completed'
        assert all(session['status'] == 'completed' for session in log['sessions'].values())
        assert log['evaluation_protocol'] == {
            'name': 'upper-center-v1',
            'trials': [dict(trial_index=i, **asdict(target)) for i, target in enumerate(scheduled)],
        }
        events = read_log_rows(cal_path, 'capture_events.jsonl')
        trial_lookup = {(target.name, target.repetition): i for i, target in enumerate(scheduled)}
        for event_name in ('target_requested', 'wait_started', 'wait_finished',
                           'sample_window_started', 'sample_started', 'sample_finished'):
            events_of_type = [event for event in events if event['event'] == event_name]
            assert [event['kind'] for event in events_of_type] == ['calibration'] * 5 + ['evaluation'] * 19
            assert all('trial_index' not in event for event in events_of_type[:5])
            assert [(event['trial_index'], event['target'], event['repetition']) for event in events_of_type[5:]] == [
                (i, target.name, target.repetition) for i, target in enumerate(scheduled)
            ]
        frames = read_log_rows(cal_path, 'capture_frames.jsonl')
        assert len(frames) == len(cal) + len(evaluation)
        for path, observations, rows in ((cal_path, cal, frames[:len(cal)]),
                                         (eval_path, evaluation, frames[len(cal):])):
            for frame_index, (row, observation) in enumerate(zip(rows, observations, strict=True)):
                assert (row['session_id'], row['frame_index'], row['timestamp_ms']) == (
                    path.name, frame_index, observation.timestamp_ms,
                )
                key = (observation.target.name, observation.target.repetition)
                assert (row['target'], row['repetition']) == key
                if path == eval_path:
                    assert row['trial_index'] == trial_lookup[key]
                else:
                    assert 'trial_index' not in row
        assert any(row['consistency']['state'] == 'move_back' for row in frames) == shifted
        assert resource_counts(state) == (1, 1, 1, 1, 1)
    assert counts[0] == counts[1]


def test_upper_cancellation_keeps_partial_evaluation_and_releases_resources(tmp_path, monkeypatch):
    app = upper_app()
    args, state, dependencies = simulated_setup(tmp_path, monkeypatch)
    original_wait_key = pair_run.cv2.waitKey
    polls = 0

    def cancel_after_some_eval_frames(delay):
        nonlocal polls
        if state['stage'] == 'evaluation:sample':
            polls += 1
            if polls == 6:
                return 27
        return original_wait_key(delay)

    monkeypatch.setattr(pair_run.cv2, 'waitKey', cancel_after_some_eval_frames)
    assert app.run(args, **dependencies) == 130
    base = args.output / args.participant
    cal, evaluation = (base / f'{args.session_id}-{suffix}' for suffix in ('CAL', 'EVAL'))
    log = json.loads((cal / 'capture_run.json').read_text())
    assert log['status'] == 'cancelled'
    assert log['sessions']['calibration']['status'] == 'completed'
    assert log['sessions']['evaluation']['status'] == 'cancelled'
    assert len(log['evaluation_protocol']['trials']) == 19
    partial = list(iter_session_observations(evaluation))
    rows = [row for row in read_log_rows(cal, 'capture_frames.jsonl') if row['session_id'] == evaluation.name]
    assert [row['timestamp_ms'] for row in rows] == [row.timestamp_ms for row in partial]
    assert 0 < len({row.target for row in partial}) < 19
    assert resource_counts(state) == (1, 1, 1, 1, 1)


def test_upper_refuses_existing_path_before_opening_resources(tmp_path, monkeypatch):
    app = upper_app()
    args, state, dependencies = simulated_setup(tmp_path, monkeypatch)
    base = args.output / args.participant
    existing = base / f'{args.session_id}-EVAL'
    existing.mkdir(parents=True)
    marker = existing / 'keep.txt'
    marker.write_text('keep')
    assert app.run(args, **dependencies) == 1
    assert resource_counts(state) == (0, 0, 0, 0, 0)
    assert marker.read_text() == 'keep'
    assert not (base / f'{args.session_id}-CAL').exists()


VALID_TARGET = ScreenTarget('center', Point2D(.5, .5), 0)


@pytest.mark.parametrize(('schedule', 'protocol'), [
    ((), 'test-v1'),
    (17, 'test-v1'),
    ((object(),), 'test-v1'),
    ((ScreenTarget(' ', Point2D(.5, .5), 0),), 'test-v1'),
    ((ScreenTarget('center', (.5, .5), 0),), 'test-v1'),
    ((ScreenTarget('center', Point2D(float('nan'), .5), 0),), 'test-v1'),
    ((ScreenTarget('center', Point2D(.5, float('inf')), 0),), 'test-v1'),
    ((ScreenTarget('center', Point2D(.5, 1.1), 0),), 'test-v1'),
    ((ScreenTarget('center', Point2D('0.5', .5), 0),), 'test-v1'),
    ((ScreenTarget('center', Point2D(.5, .5), -1),), 'test-v1'),
    ((ScreenTarget('center', Point2D(.5, .5), 1.5),), 'test-v1'),
    ((ScreenTarget('center', Point2D(.5, .5), True),), 'test-v1'),
    ((VALID_TARGET, VALID_TARGET), 'test-v1'),
    ((VALID_TARGET,), None),
    ((VALID_TARGET,), '  '),
    (None, 'test-v1'),
])
def test_invalid_custom_schedule_is_rejected_before_resources(tmp_path, schedule, protocol):
    args = record_pair.build_parser().parse_args(['--participant', 'P01', '--session-id', 'Invalid'])
    args.output = tmp_path / 'raw'

    def unexpected_resource(*args):
        pytest.fail('an invalid schedule opened a camera or provider')

    with pytest.raises(ValueError, match='evaluation_'):
        pair_run.run_pair(args, camera_factory=unexpected_resource, provider_factory=unexpected_resource,
                          evaluation_schedule=schedule, evaluation_protocol=protocol)
    assert not args.output.exists()


def test_upper_help_uses_pair_options_and_default_timings(capsys):
    app = upper_app()
    with pytest.raises(SystemExit) as error:
        app.main(['--help'])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert 'python -m gaze_lab.apps.record_upper' in help_text
    assert '--calibration-target-ms' in help_text and '--evaluation-target-ms' in help_text
    args = app.build_parser().parse_args(['--participant', 'P01', '--session-id', 'Test'])
    assert (args.settle_ms, args.calibration_target_ms, args.evaluation_target_ms) == (1500, 3000, 2500)
