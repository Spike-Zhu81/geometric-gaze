from gaze_lab.session.models import SessionKind
from gaze_lab.session.targets import build_schedule


def test_calibration_schedule_has_center_and_four_corners() -> None:
    schedule = build_schedule(SessionKind.CALIBRATION, repetitions=1, seed=7)

    assert schedule[0].name == "center"
    assert {target.name for target in schedule} == {
        "center",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    }
    assert len(schedule) == 5


def test_evaluation_schedule_is_seeded_and_has_27_trials() -> None:
    first = build_schedule(SessionKind.EVALUATION, repetitions=3, seed=9)
    second = build_schedule(SessionKind.EVALUATION, repetitions=3, seed=9)
    different = build_schedule(SessionKind.EVALUATION, repetitions=3, seed=10)

    assert first == second
    assert first != different
    assert len(first) == 27
    assert {target.repetition for target in first} == {0, 1, 2}
    assert sum(target.name == "center" for target in first) == 3


def test_schedule_rejects_nonpositive_repetitions() -> None:
    try:
        build_schedule(SessionKind.EVALUATION, repetitions=0, seed=9)
    except ValueError as error:
        assert "repetitions" in str(error)
    else:
        raise AssertionError("expected invalid repetitions to be rejected")
