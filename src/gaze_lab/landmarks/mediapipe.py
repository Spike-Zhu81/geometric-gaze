from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gaze_lab.contracts import Point2D
from gaze_lab.features.indices import EXPECTED_LANDMARK_COUNT


LandmarkerFactory = Callable[[Path], Any]
ImageFactory = Callable[[np.ndarray], Any]


def _create_mediapipe_runtime(
    model_path: Path,
) -> tuple[Any, ImageFactory]:
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def image_factory(rgb: np.ndarray) -> Any:
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    return landmarker, image_factory


class MediaPipeLandmarkProvider:
    """Synchronous MediaPipe VIDEO-mode adapter for unmirrored BGR frames."""

    def __init__(
        self,
        model_path: Path,
        *,
        landmarker_factory: LandmarkerFactory | None = None,
    ) -> None:
        if landmarker_factory is None:
            self._landmarker, self._image_factory = _create_mediapipe_runtime(
                model_path
            )
        else:
            self._landmarker = landmarker_factory(model_path)
            self._image_factory = lambda rgb: rgb
        self._last_timestamp_ms: int | None = None

    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> tuple[Point2D, ...] | None:
        if (
            self._last_timestamp_ms is not None
            and timestamp_ms <= self._last_timestamp_ms
        ):
            raise ValueError("timestamps must be strictly increasing")
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        image = self._image_factory(rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        if len(landmarks) != EXPECTED_LANDMARK_COUNT:
            raise ValueError(
                f"expected {EXPECTED_LANDMARK_COUNT} landmarks, got {len(landmarks)}"
            )
        return tuple(
            Point2D(float(landmark.x), float(landmark.y))
            for landmark in landmarks
        )

    def close(self) -> None:
        self._landmarker.close()
