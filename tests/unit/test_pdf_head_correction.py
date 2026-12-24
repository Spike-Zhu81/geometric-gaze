import pytest

from gaze_lab.contracts import FusedEyeSignal, Point2D
from gaze_lab.head_pose.pdf_correction import apply_pdf_head_correction


SIGNAL = FusedEyeSignal(x=0.1, y=-0.2, left_weight=0.5, right_weight=0.5)


def test_baseline_yaw_produces_zero_correction() -> None:
    corrected = apply_pdf_head_correction(
        SIGNAL,
        current_yaw=0.04,
        base_yaw=0.04,
        k_cancel_x=0.8,
        max_abs_delta=0.18,
    )

    assert corrected == Point2D(0.1, -0.2)


@pytest.mark.parametrize(
    ("current_yaw", "expected_x"),
    ((0.08, 0.132), (-0.08, 0.068)),
)
def test_yaw_delta_changes_only_horizontal_signal(
    current_yaw: float, expected_x: float
) -> None:
    corrected = apply_pdf_head_correction(
        SIGNAL,
        current_yaw=current_yaw,
        base_yaw=0.0,
        k_cancel_x=0.4,
        max_abs_delta=0.18,
    )

    assert corrected.x == pytest.approx(expected_x)
    assert corrected.y == SIGNAL.y


def test_head_correction_rejects_excessive_pose_delta() -> None:
    with pytest.raises(ValueError, match="pose_out_of_range"):
        apply_pdf_head_correction(
            SIGNAL,
            current_yaw=0.19,
            base_yaw=0.0,
            k_cancel_x=0.8,
            max_abs_delta=0.18,
        )
