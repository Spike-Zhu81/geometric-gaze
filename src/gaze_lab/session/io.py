from collections.abc import Iterator
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from gaze_lab.contracts import FrameSize, Point2D
from gaze_lab.session.models import (
    ScreenTarget,
    SessionKind,
    SessionMetadata,
)


def _safe_component(value: str, field: str) -> str:
    if not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError(f"{field} must be a single safe path component")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class SessionObservation:
    timestamp_ms: int
    target: ScreenTarget
    frame_bgr: np.ndarray


def load_session_metadata(session_path: Path) -> SessionMetadata:
    payload = json.loads(
        (session_path / "metadata.json").read_text(encoding="utf-8")
    )
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported session schema")
    return SessionMetadata(
        schema_version=1,
        participant_alias=str(payload["participant_alias"]),
        session_id=str(payload["session_id"]),
        kind=SessionKind(str(payload["kind"])),
        created_at=str(payload["created_at"]),
        screen_width_px=int(payload["screen_width_px"]),
        screen_height_px=int(payload["screen_height_px"]),
        random_seed=int(payload["random_seed"]),
    )


def _target_from_record(payload: object) -> ScreenTarget:
    if not isinstance(payload, dict):
        raise ValueError("invalid target record")
    normalized = payload.get("normalized")
    if not isinstance(normalized, dict):
        raise ValueError("invalid target coordinates")
    return ScreenTarget(
        name=str(payload["name"]),
        normalized=Point2D(float(normalized["x"]), float(normalized["y"])),
        repetition=int(payload["repetition"]),
    )


def iter_session_observations(
    session_path: Path,
) -> Iterator[SessionObservation]:
    """Replay synchronized frames and target records in stored order."""
    video = cv2.VideoCapture(str(session_path / "frames.mp4"))
    if not video.isOpened():
        video.release()
        raise RuntimeError(f"could not open session video: {session_path}")

    try:
        with (session_path / "targets.jsonl").open(
            "r", encoding="utf-8"
        ) as records:
            for line_number, line in enumerate(records, start=1):
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError(f"invalid target record at line {line_number}")
                ok, frame = video.read()
                if not ok or frame is None:
                    raise ValueError("session has fewer video frames than target records")
                yield SessionObservation(
                    timestamp_ms=int(payload["timestamp_ms"]),
                    target=_target_from_record(payload.get("target")),
                    frame_bgr=frame,
                )

        has_extra_frame, _ = video.read()
        if has_extra_frame:
            raise ValueError("session has more video frames than target records")
    finally:
        video.release()


class SessionWriter:
    """Append-only writer for synchronized target observations and video."""

    def __init__(
        self,
        output_root: Path,
        metadata: SessionMetadata,
        *,
        frame_size: FrameSize,
        fps: float,
    ) -> None:
        if metadata.schema_version != 1:
            raise ValueError("unsupported session schema")
        if frame_size.width <= 0 or frame_size.height <= 0:
            raise ValueError("frame dimensions must be positive")
        if fps <= 0.0:
            raise ValueError("fps must be positive")

        participant_alias = _safe_component(
            metadata.participant_alias, "participant_alias"
        )
        session_id = _safe_component(metadata.session_id, "session_id")
        self.session_path = output_root / participant_alias / session_id
        self.session_path.mkdir(parents=True, exist_ok=False)
        self._frame_size = frame_size
        self._closed = False

        metadata_path = self.session_path / "metadata.json"
        temporary_metadata = metadata_path.with_suffix(".json.tmp")
        try:
            temporary_metadata.write_text(
                json.dumps(asdict(metadata), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary_metadata.replace(metadata_path)
        finally:
            temporary_metadata.unlink(missing_ok=True)

        self._targets_file = (self.session_path / "targets.jsonl").open(
            "x", encoding="utf-8"
        )
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._video = cv2.VideoWriter(
            str(self.session_path / "frames.mp4"),
            fourcc,
            fps,
            (frame_size.width, frame_size.height),
        )
        if not self._video.isOpened():
            self._targets_file.close()
            raise RuntimeError("could not initialize MP4 session writer")

    def append_observation(
        self,
        *,
        timestamp_ms: int,
        target: ScreenTarget,
        frame_bgr: np.ndarray,
    ) -> None:
        if self._closed:
            raise RuntimeError("session writer is closed")
        expected_shape = (
            self._frame_size.height,
            self._frame_size.width,
            3,
        )
        if frame_bgr.shape != expected_shape or frame_bgr.dtype != np.uint8:
            raise ValueError(
                f"frame must be uint8 BGR with shape {expected_shape}"
            )

        record = {"timestamp_ms": timestamp_ms, "target": asdict(target)}
        self._targets_file.write(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self._targets_file.flush()
        self._video.write(frame_bgr)

    def close(self) -> None:
        if self._closed:
            return
        self._targets_file.close()
        self._video.release()
        self._closed = True

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
