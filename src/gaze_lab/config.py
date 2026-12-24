from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AlgorithmConfig:
    ema_alpha: float = 0.2
    k_cancel_x: float = 0.8
    min_eye_openness: float = 0.15
    min_iris_width_px: float = 2.0
    max_abs_yaw_delta: float = 0.18
    max_abs_roll_deg: float = 30.0
    max_mapping_ratio: float = 1.2
    min_calibration_samples: int = 20
    max_calibration_std: float = 0.05
    min_mapping_span: float = 0.01
    calibration_noise_multiplier: float = 3.0
    min_calibration_coverage: float = 0.4
    min_calibration_duration_ms: int = 1000
    max_calibration_gap_ms: int = 150
    calibration_motion_floor: float = 0.01
    ema_reset_after_invalid_ms: int = 500
