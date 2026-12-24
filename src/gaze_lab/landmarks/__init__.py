"""Face-landmark provider interfaces and adapters."""

from gaze_lab.landmarks.base import LandmarkProvider
from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider

__all__ = ["LandmarkProvider", "MediaPipeLandmarkProvider"]
