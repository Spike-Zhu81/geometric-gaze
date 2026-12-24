import numpy as np
import pytest

from gaze_lab.capture.camera import Camera


class FakeCapture:
    def __init__(self, *, opened: bool = True) -> None:
        self.opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def get(self, property_id: int) -> float:
        return {3: 640.0, 4: 480.0, 5: 30.0}.get(property_id, 0.0)

    def read(self) -> tuple[bool, np.ndarray]:
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def test_camera_exposes_measured_properties_and_releases() -> None:
    fake = FakeCapture()
    camera = Camera(0, capture_factory=lambda index: fake)

    timestamp_ms, frame = camera.read()
    camera.close()

    assert camera.width == 640
    assert camera.height == 480
    assert camera.fps == 30.0
    assert timestamp_ms >= 0
    assert frame.shape == (480, 640, 3)
    assert fake.released


def test_camera_rejects_unavailable_device() -> None:
    fake = FakeCapture(opened=False)

    with pytest.raises(RuntimeError, match="camera 2"):
        Camera(2, capture_factory=lambda index: fake)

    assert fake.released
