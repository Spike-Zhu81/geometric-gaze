from gaze_lab.contracts import Point2D
from gaze_lab.ui.overlay import display_point, format_performance_line


def test_display_mirroring_never_changes_algorithm_point() -> None:
    algorithm_point = Point2D(0.2, 0.7)

    assert display_point(algorithm_point, mirrored=False) == Point2D(0.2, 0.7)
    assert display_point(algorithm_point, mirrored=True) == Point2D(0.8, 0.7)
    assert algorithm_point == Point2D(0.2, 0.7)


def test_performance_line_labels_live_and_processing_fps() -> None:
    line = format_performance_line(
        live_fps=18.0, processing_fps=25.0, latency_ms=40.0
    )

    assert line == "live fps: 18.0  processing fps: 25.0  latency: 40.00 ms"
