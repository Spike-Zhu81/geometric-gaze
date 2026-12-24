import csv
from dataclasses import asdict, fields
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from gaze_lab.metrics.summary import MetricRow, summarize_rows


def _write_csv(rows: list[MetricRow], path: Path) -> None:
    field_names = [field.name for field in fields(MetricRow)]
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def _write_error_histogram(rows: list[MetricRow], path: Path) -> None:
    values = [
        row.pixel_error_px
        for row in rows
        if row.valid and row.pixel_error_px is not None
    ]
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    if values:
        axis.hist(values, bins=min(10, max(1, len(values))), color="#2878b5")
    else:
        axis.text(0.5, 0.5, "No valid observations", ha="center", va="center")
    axis.set_title("Gaze Error Distribution")
    axis.set_xlabel("Pixel error (px)")
    axis.set_ylabel("Observation count")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_target_plot(rows: list[MetricRow], path: Path) -> None:
    by_target: dict[str, list[float]] = {}
    for row in rows:
        if row.valid and row.pixel_error_px is not None:
            by_target.setdefault(row.target_name, []).append(row.pixel_error_px)

    labels = sorted(by_target)
    values = [fmean(by_target[label]) for label in labels]
    figure, axis = plt.subplots(figsize=(7.2, 4.0))
    if labels:
        axis.bar(labels, values, color="#45a778")
        axis.tick_params(axis="x", rotation=30)
    else:
        axis.text(0.5, 0.5, "No valid observations", ha="center", va="center")
    axis.set_title("Mean Error by Target")
    axis.set_ylabel("Pixel error (px)")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def write_report(rows: list[MetricRow], output_dir: Path) -> None:
    """Write deterministic descriptive artifacts without significance claims."""
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = summarize_rows(rows)

    _write_csv(rows, output_dir / "metrics.csv")
    (output_dir / "summary.json").write_text(
        json.dumps(
            {"schema_version": 1, "groups": groups},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        "# 视线估计评估报告\n\n"
        f"- 观测总数：{len(rows)}\n"
        f"- 分组数：{len(groups)}\n\n"
        "## 解释边界\n\n"
        "本报告仅提供描述性统计。参与者和样本量较小，"
        "不能据此做总体显著性、跨人群泛化或产品性能承诺。\n",
        encoding="utf-8",
    )
    _write_error_histogram(rows, output_dir / "error_histogram.png")
    _write_target_plot(rows, output_dir / "target_error.png")
