"""Gaze error metrics and descriptive summaries."""

from gaze_lab.metrics.errors import (
    angular_error_deg,
    physical_error_cm,
    pixel_error,
)
from gaze_lab.metrics.summary import MetricRow, summarize_rows

__all__ = [
    "MetricRow",
    "angular_error_deg",
    "physical_error_cm",
    "pixel_error",
    "summarize_rows",
]
