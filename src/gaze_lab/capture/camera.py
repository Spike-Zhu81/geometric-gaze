from collections.abc import Callable
from time import monotonic_ns
from types import TracebackType
from typing import Any

import cv2
import numpy as np


CaptureFactory = Callable[[int], Any]


class Camera:
    def __init__(
        self, index: int, *, capture_factory: CaptureFactory | None = None
    ) -> None:
        factory = capture_factory or cv2.VideoCapture
        self._capture = factory(index)
        self._index = index
        self._closed = False
        self._last_timestamp_ms: int | None = None
        if not self._capture.isOpened():
            self._capture.release()
            self._closed = True
            raise RuntimeError(f"could not open camera {index}")

        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        measured_fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self.fps = measured_fps if measured_fps > 0.0 else 30.0
        if self.width <= 0 or self.height <= 0:
            self.close()
            raise RuntimeError(f"camera {index} returned invalid frame dimensions")

    def read(self) -> tuple[int, np.ndarray]:
        if self._closed:
            raise RuntimeError("camera is closed")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"could not read camera {self._index}")

        timestamp_ms = monotonic_ns() // 1_000_000
        if self._last_timestamp_ms is not None:
            timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms, frame

    def close(self) -> None:
        if self._closed:
            return
        self._capture.release()
        self._closed = True

    def __enter__(self) -> "Camera":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
