from typing import Protocol

import numpy as np

from gaze_lab.contracts import Point2D


class LandmarkProvider(Protocol):
    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> tuple[Point2D, ...] | None: ...

    def close(self) -> None: ...
