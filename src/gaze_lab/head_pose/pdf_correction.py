from gaze_lab.contracts import FusedEyeSignal, Point2D


def apply_pdf_head_correction(
    signal: FusedEyeSignal,
    *,
    current_yaw: float,
    base_yaw: float,
    k_cancel_x: float,
    max_abs_delta: float,
) -> Point2D:
    """Apply a normalized nose-offset correction to horizontal gaze."""
    yaw_delta = current_yaw - base_yaw
    if abs(yaw_delta) > max_abs_delta:
        raise ValueError("pose_out_of_range")
    return Point2D(signal.x + yaw_delta * k_cancel_x, signal.y)
