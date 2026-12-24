import argparse

import pytest

from gaze_lab.apps import calibrate, demo, evaluate, record


@pytest.mark.parametrize(
    ("builder", "required_options"),
    (
        (
            record.build_parser,
            ("--participant", "--kind", "--session-id", "--output", "--camera", "--seed"),
        ),
        (calibrate.build_parser, ("--session", "--profile")),
        (demo.build_parser, ("--profile", "--model", "--camera")),
        (evaluate.build_parser, ("--session", "--profile", "--report")),
    ),
)
def test_cli_help_lists_required_options(
    builder: type[argparse.ArgumentParser],
    required_options: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = builder()

    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["--help"])

    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert all(option in help_text for option in required_options)
