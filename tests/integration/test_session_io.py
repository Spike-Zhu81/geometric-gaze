import json
from pathlib import Path

import numpy as np
import pytest

from gaze_lab.contracts import FrameSize, Point2D
from gaze_lab.session.io import (
    SessionWriter,
    iter_session_observations,
    load_session_metadata,
)
from gaze_lab.session.models import (
    ScreenTarget,
    SessionKind,
    SessionMetadata,
)


def metadata() -> SessionMetadata:
    return SessionMetadata(
        schema_version=1,
        participant_alias="P01",
        session_id="P01-S1-CAL",
        kind=SessionKind.CALIBRATION,
        created_at="2026-08-14T12:00:00+09:00",
        screen_width_px=1920,
        screen_height_px=1080,
        random_seed=7,
    )


def test_session_writer_persists_metadata_targets_and_video(tmp_path: Path) -> None:
    target = ScreenTarget("center", Point2D(0.5, 0.5), repetition=0)
    black = np.zeros((48, 64, 3), dtype=np.uint8)
    white = np.full((48, 64, 3), 255, dtype=np.uint8)

    with SessionWriter(
        tmp_path,
        metadata(),
        frame_size=FrameSize(64, 48),
        fps=30.0,
    ) as writer:
        writer.append_observation(timestamp_ms=101, target=target, frame_bgr=black)
        writer.append_observation(timestamp_ms=134, target=target, frame_bgr=white)
        session_path = writer.session_path

    metadata_path = session_path / "metadata.json"
    targets_path = session_path / "targets.jsonl"
    video_path = session_path / "frames.mp4"
    assert metadata_path.is_file()
    assert targets_path.is_file()
    assert video_path.is_file()
    assert video_path.stat().st_size > 0
    assert json.loads(metadata_path.read_text(encoding="utf-8"))["participant_alias"] == "P01"
    rows = [json.loads(line) for line in targets_path.read_text().splitlines()]
    assert [row["timestamp_ms"] for row in rows] == [101, 134]
    assert [row["target"]["name"] for row in rows] == ["center", "center"]
    assert load_session_metadata(session_path) == metadata()
    observations = list(iter_session_observations(session_path))
    assert [item.timestamp_ms for item in observations] == [101, 134]
    assert [item.target for item in observations] == [target, target]
    assert all(item.frame_bgr.shape == (48, 64, 3) for item in observations)


def test_session_writer_never_reopens_existing_session(tmp_path: Path) -> None:
    with SessionWriter(
        tmp_path,
        metadata(),
        frame_size=FrameSize(64, 48),
        fps=30.0,
    ):
        pass

    with pytest.raises(FileExistsError):
        SessionWriter(
            tmp_path,
            metadata(),
            frame_size=FrameSize(64, 48),
            fps=30.0,
        )
