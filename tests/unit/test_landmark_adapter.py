from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from gaze_lab.contracts import Point2D
from gaze_lab.landmarks.base import LandmarkProvider
from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider


class FakeProvider:
    def detect(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> tuple[Point2D, ...] | None:
        return (Point2D(float(frame_bgr[0, 0, 0]), float(timestamp_ms)),)

    def close(self) -> None:
        return None


def use_provider(provider: LandmarkProvider) -> tuple[Point2D, ...] | None:
    return provider.detect(np.zeros((1, 1, 3), dtype=np.uint8), 7)


def test_protocol_accepts_provider_without_importing_mediapipe_runtime() -> None:
    assert use_provider(FakeProvider()) == (Point2D(0.0, 7.0),)


class FakeLandmarker:
    def __init__(self, results: list[Any]) -> None:
        self.results = results
        self.received_images: list[np.ndarray] = []
        self.received_timestamps: list[int] = []
        self.closed = False

    def detect_for_video(self, image: np.ndarray, timestamp_ms: int) -> Any:
        self.received_images.append(image)
        self.received_timestamps.append(timestamp_ms)
        return self.results.pop(0)

    def close(self) -> None:
        self.closed = True


def result_with_count(count: int) -> Any:
    landmarks = [
        SimpleNamespace(x=index / 1000.0, y=index / 2000.0)
        for index in range(count)
    ]
    return SimpleNamespace(face_landmarks=[landmarks])


def test_adapter_converts_bgr_and_preserves_landmark_order() -> None:
    fake = FakeLandmarker([result_with_count(478)])
    requested_paths: list[Path] = []
    provider = MediaPipeLandmarkProvider(
        Path("unused.task"),
        landmarker_factory=lambda path: requested_paths.append(path) or fake,
    )
    frame = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)

    points = provider.detect(frame, timestamp_ms=12)

    assert requested_paths == [Path("unused.task")]
    assert np.array_equal(
        fake.received_images[0],
        np.array([[[3, 2, 1], [6, 5, 4]]], dtype=np.uint8),
    )
    assert fake.received_images[0].flags.c_contiguous
    assert fake.received_timestamps == [12]
    assert points is not None
    assert len(points) == 478
    assert points[0] == Point2D(0.0, 0.0)
    assert points[477] == Point2D(0.477, 0.2385)


def test_adapter_returns_none_when_no_face_is_detected() -> None:
    fake = FakeLandmarker([SimpleNamespace(face_landmarks=[])])
    provider = MediaPipeLandmarkProvider(
        Path("unused.task"), landmarker_factory=lambda path: fake
    )

    assert provider.detect(np.zeros((2, 2, 3), dtype=np.uint8), 1) is None


def test_adapter_requires_strictly_increasing_timestamps() -> None:
    fake = FakeLandmarker([result_with_count(478)])
    provider = MediaPipeLandmarkProvider(
        Path("unused.task"), landmarker_factory=lambda path: fake
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    provider.detect(frame, 10)

    with pytest.raises(ValueError, match="strictly increasing"):
        provider.detect(frame, 10)


def test_adapter_rejects_non_478_landmark_result() -> None:
    fake = FakeLandmarker([result_with_count(477)])
    provider = MediaPipeLandmarkProvider(
        Path("unused.task"), landmarker_factory=lambda path: fake
    )

    with pytest.raises(ValueError, match="expected 478"):
        provider.detect(np.zeros((2, 2, 3), dtype=np.uint8), 1)


def test_adapter_closes_landmarker() -> None:
    fake = FakeLandmarker([])
    provider = MediaPipeLandmarkProvider(
        Path("unused.task"), landmarker_factory=lambda path: fake
    )

    provider.close()

    assert fake.closed
