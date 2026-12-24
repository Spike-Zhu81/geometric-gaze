"""Prediction validity gates and temporal stabilization."""

from gaze_lab.stabilization.blink import eyes_are_open
from gaze_lab.stabilization.ema import Ema2D

__all__ = ["Ema2D", "eyes_are_open"]
