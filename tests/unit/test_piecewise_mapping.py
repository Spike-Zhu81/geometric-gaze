import pytest

from gaze_lab.calibration.models import MappingReferences
from gaze_lab.contracts import Point2D
from gaze_lab.mapping.piecewise import map_to_screen


REFERENCES = MappingReferences(
    center=Point2D(0.0, 0.0),
    left=-1.0,
    right=1.0,
    top=-2.0,
    bottom=2.0,
)


@pytest.mark.parametrize(
    ("signal", "expected"),
    (
        (Point2D(0.0, 0.0), Point2D(0.5, 0.5)),
        (Point2D(-1.0, 0.0), Point2D(0.0, 0.5)),
        (Point2D(1.0, -2.0), Point2D(1.0, 0.0)),
        (Point2D(1.0, 2.0), Point2D(1.0, 1.0)),
    ),
)
def test_piecewise_mapping(signal: Point2D, expected: Point2D) -> None:
    assert map_to_screen(signal, REFERENCES) == expected


def test_mapping_is_continuous_around_center() -> None:
    left = map_to_screen(Point2D(-1e-9, 0.0), REFERENCES)
    right = map_to_screen(Point2D(1e-9, 0.0), REFERENCES)

    assert left.x == pytest.approx(0.5 - 0.5e-9)
    assert right.x == pytest.approx(0.5 + 0.5e-9)


def test_mapping_rejects_unvalidated_extrapolation() -> None:
    with pytest.raises(ValueError, match="mapping_out_of_range"):
        map_to_screen(Point2D(1.5, 0.0), REFERENCES)


def test_mapping_rejects_degenerate_reference() -> None:
    references = MappingReferences(
        center=Point2D(0.0, 0.0),
        left=0.0,
        right=1.0,
        top=-1.0,
        bottom=1.0,
    )

    with pytest.raises(ValueError, match="invalid_mapping_reference"):
        map_to_screen(Point2D(-0.1, 0.0), references)
