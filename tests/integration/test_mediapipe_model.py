import math
import os
from pathlib import Path

import cv2
import pytest

from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider


@pytest.mark.model
def test_real_mediapipe_model_detects_478_points() -> None:
    model_value = os.environ.get("GAZE_FACE_MODEL")
    image_value = os.environ.get("GAZE_TEST_IMAGE")
    if not model_value or not image_value:
        pytest.skip("set GAZE_FACE_MODEL and GAZE_TEST_IMAGE for the model test")

    frame = cv2.imread(str(Path(image_value)))
    if frame is None:
        pytest.fail(f"could not read test portrait: {image_value}")

    provider = MediaPipeLandmarkProvider(Path(model_value))
    try:
        points = provider.detect(frame, timestamp_ms=1)
    finally:
        provider.close()

    assert points is not None
    assert len(points) == 478
    assert all(math.isfinite(point.x) and math.isfinite(point.y) for point in points)
    assert all(-0.5 <= point.x <= 1.5 and -0.5 <= point.y <= 1.5 for point in points)
