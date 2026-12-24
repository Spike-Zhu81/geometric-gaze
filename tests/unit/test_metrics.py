import pytest

from gaze_lab.contracts import Point2D
from gaze_lab.metrics.errors import (
    angular_error_deg,
    physical_error_cm,
    pixel_error,
)
from gaze_lab.metrics.summary import MetricRow, summarize_rows


def test_pixel_error_uses_screen_dimensions() -> None:
    result = pixel_error(
        Point2D(0.0, 0.0), Point2D(0.3, 0.4), width_px=100, height_px=100
    )

    assert result == pytest.approx(50.0)


def test_physical_and_angular_errors() -> None:
    centimetres = physical_error_cm(
        Point2D(0.0, 0.0),
        Point2D(0.3, 0.4),
        width_cm=100.0,
        height_cm=100.0,
    )

    assert centimetres == pytest.approx(50.0)
    assert angular_error_deg(
        centimetres, viewing_distance_cm=50.0
    ) == pytest.approx(45.0)


def test_physical_units_are_optional() -> None:
    assert (
        physical_error_cm(
            Point2D(0.0, 0.0),
            Point2D(0.3, 0.4),
            width_cm=None,
            height_cm=100.0,
        )
        is None
    )
    assert angular_error_deg(None, viewing_distance_cm=50.0) is None


def test_summary_preserves_group_labels_and_invalid_rate() -> None:
    rows = [
        MetricRow(
            participant_alias="P01",
            session_id="S1",
            frame_index=0,
            timestamp_ms=100,
            repetition=0,
            target_name="center",
            condition="normal",
            valid=True,
            validity_reason="valid",
            pixel_error_px=10.0,
            physical_error_cm=None,
            angular_error_deg=None,
            source_fps=30.0,
            processing_fps=100.0,
            latency_ms=5.0,
        ),
        MetricRow(
            participant_alias="P01",
            session_id="S1",
            frame_index=1,
            timestamp_ms=133,
            repetition=0,
            target_name="center",
            condition="normal",
            valid=False,
            validity_reason="blink",
            pixel_error_px=None,
            physical_error_cm=None,
            angular_error_deg=None,
            source_fps=20.0,
            processing_fps=80.0,
            latency_ms=7.0,
        ),
    ]

    summary = summarize_rows(rows)

    assert len(summary) == 1
    assert summary[0]["participant_alias"] == "P01"
    assert summary[0]["target_name"] == "center"
    assert summary[0]["count"] == 2
    assert summary[0]["valid_count"] == 1
    assert summary[0]["invalid_rate"] == pytest.approx(0.5)
    assert summary[0]["invalid_reason_rates"] == {"blink": pytest.approx(0.5)}
    assert summary[0]["pixel_error_px"]["mean"] == pytest.approx(10.0)
    assert summary[0]["source_fps_median"] == pytest.approx(25.0)
    assert summary[0]["processing_fps_median"] == pytest.approx(90.0)
    assert summary[0]["processing_fps_p05"] == pytest.approx(81.0)
    assert summary[0]["latency_ms_median"] == pytest.approx(6.0)
