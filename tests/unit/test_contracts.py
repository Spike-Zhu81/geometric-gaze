from dataclasses import FrozenInstanceError

import pytest

from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import Point2D, ValidityReason


def test_point2d_is_immutable() -> None:
    point = Point2D(0.25, 0.75)

    with pytest.raises(FrozenInstanceError):
        point.x = 0.5  # type: ignore[misc]


def test_default_config_matches_design() -> None:
    config = AlgorithmConfig()

    assert config.ema_alpha == 0.2
    assert config.k_cancel_x == 0.8
    assert config.min_eye_openness == 0.15
    assert config.max_mapping_ratio == 1.2
    assert ValidityReason.BLINK.value == "blink"
