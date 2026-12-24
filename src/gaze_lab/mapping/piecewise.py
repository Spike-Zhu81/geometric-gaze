from gaze_lab.calibration.models import MappingReferences
from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import Point2D


def map_axis(
    value: float,
    *,
    center: float,
    lower: float,
    upper: float,
    max_ratio: float,
) -> float:
    """Map one signal axis continuously around its calibrated centre."""
    anchor = upper if value >= center else lower
    denominator = anchor - center
    if abs(denominator) < 1e-9:
        raise ValueError("invalid_mapping_reference")

    ratio = (value - center) / denominator
    if ratio < 0.0 or ratio > max_ratio:
        raise ValueError("mapping_out_of_range")

    if value >= center:
        mapped = 0.5 + ratio * 0.5
    else:
        mapped = 0.5 - ratio * 0.5
    return min(1.0, max(0.0, mapped))


def map_to_screen(
    signal: Point2D,
    references: MappingReferences,
    config: AlgorithmConfig = AlgorithmConfig(),
) -> Point2D:
    """Map corrected gaze into normalized unmirrored screen coordinates."""
    return Point2D(
        map_axis(
            signal.x,
            center=references.center.x,
            lower=references.left,
            upper=references.right,
            max_ratio=config.max_mapping_ratio,
        ),
        map_axis(
            signal.y,
            center=references.center.y,
            lower=references.top,
            upper=references.bottom,
            max_ratio=config.max_mapping_ratio,
        ),
    )
