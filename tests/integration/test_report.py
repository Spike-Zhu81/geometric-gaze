import json
from pathlib import Path

from gaze_lab.metrics.summary import MetricRow
from gaze_lab.reporting.report import write_report


def synthetic_rows() -> list[MetricRow]:
    values = (
        ("center", True, "valid", 10.0, 0.5, 0.6, 30.0, 5.0),
        ("center", True, "valid", 20.0, 1.0, 1.2, 29.0, 6.0),
        ("center", False, "blink", None, None, None, 28.0, 4.0),
        ("top_left", True, "valid", 30.0, 1.5, 1.8, 27.0, 7.0),
        ("top_left", True, "valid", 40.0, 2.0, 2.4, 26.0, 8.0),
        ("top_left", True, "valid", 50.0, 2.5, 3.0, 25.0, 9.0),
    )
    return [
        MetricRow(
            participant_alias="P01",
            session_id="S1",
            frame_index=index,
            timestamp_ms=100 + index * 33,
            repetition=0,
            target_name=target,
            condition="normal",
            valid=valid,
            validity_reason=reason,
            pixel_error_px=pixel,
            physical_error_cm=physical,
            angular_error_deg=angular,
            source_fps=source_fps,
            processing_fps=1000.0 / latency,
            latency_ms=latency,
        )
        for index, (
            target,
            valid,
            reason,
            pixel,
            physical,
            angular,
            source_fps,
            latency,
        ) in enumerate(values)
    ]


def test_write_report_creates_all_static_artifacts(tmp_path: Path) -> None:
    write_report(synthetic_rows(), tmp_path)

    expected = {
        "metrics.csv",
        "summary.json",
        "report.md",
        "error_histogram.png",
        "target_error.png",
    }
    assert expected == {path.name for path in tmp_path.iterdir()}

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["groups"][0]["participant_alias"] == "P01"
    assert {group["target_name"] for group in summary["groups"]} == {
        "center",
        "top_left",
    }
    assert "样本量较小" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert (tmp_path / "error_histogram.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (tmp_path / "target_error.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
