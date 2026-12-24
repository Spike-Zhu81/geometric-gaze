from collections.abc import Callable, Sequence
from time import perf_counter
from math import radians

from gaze_lab.calibration.models import CalibrationProfile
from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import (
    FrameSize,
    GazePrediction,
    Point2D,
    ValidityReason,
)
from gaze_lab.features.eyes import extract_eye_features, fuse_eyes
from gaze_lab.features.face import extract_face_features
from gaze_lab.features.indices import (
    EXPECTED_LANDMARK_COUNT,
    LEFT_IRIS,
    NOSE_TIP_INDEX,
    RIGHT_IRIS,
)
from gaze_lab.head_pose.pdf_correction import apply_pdf_head_correction
from gaze_lab.mapping.piecewise import map_to_screen
from gaze_lab.stabilization.blink import eyes_are_open
from gaze_lab.stabilization.ema import Ema2D


class GazePipeline:
    """Stateful temporal shell around the pure geometric gaze algorithm."""

    def __init__(
        self,
        config: AlgorithmConfig = AlgorithmConfig(),
        *,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.config = config
        self._ema = Ema2D(config.ema_alpha)
        self._clock = clock
        self._invalid_since_ms: int | None = None

    def reset(self) -> None:
        self._ema.reset()
        self._invalid_since_ms = None

    def _skip_invalid(self, timestamp_ms: int) -> None:
        self._ema.skip()
        if self._invalid_since_ms is None:
            self._invalid_since_ms = timestamp_ms
        elif (
            timestamp_ms - self._invalid_since_ms
            >= self.config.ema_reset_after_invalid_ms
        ):
            self._ema.reset()

    def _result(
        self,
        *,
        started_at: float,
        timestamp_ms: int,
        validity: ValidityReason,
        raw_signal: Point2D | None = None,
        corrected_signal: Point2D | None = None,
        screen_point: Point2D | None = None,
        smoothed_point: Point2D | None = None,
        left_weight: float | None = None,
        right_weight: float | None = None,
        yaw_delta: float | None = None,
        roll_radians: float | None = None,
    ) -> GazePrediction:
        return GazePrediction(
            timestamp_ms=timestamp_ms,
            raw_signal=raw_signal,
            corrected_signal=corrected_signal,
            screen_point=screen_point,
            smoothed_point=smoothed_point,
            latency_ms=(self._clock() - started_at) * 1000.0,
            left_weight=left_weight,
            right_weight=right_weight,
            yaw_delta=yaw_delta,
            validity=validity,
            roll_radians=roll_radians,
        )

    def predict(
        self,
        points: Sequence[Point2D] | None,
        frame_size: FrameSize,
        *,
        timestamp_ms: int,
        profile: CalibrationProfile,
    ) -> GazePrediction:
        started_at = self._clock()
        if points is None:
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                validity=ValidityReason.NO_FACE,
            )
        if len(points) != EXPECTED_LANDMARK_COUNT:
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                validity=ValidityReason.MISSING_LANDMARKS,
            )

        try:
            left = extract_eye_features(points, LEFT_IRIS, frame_size, self.config)
            right = extract_eye_features(points, RIGHT_IRIS, frame_size, self.config)
            face = extract_face_features(points, nose_index=NOSE_TIP_INDEX, frame_size=frame_size)
        except (IndexError, ValueError):
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                validity=ValidityReason.INVALID_GEOMETRY,
            )

        if abs(face.roll_radians) > radians(self.config.max_abs_roll_deg):
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at, timestamp_ms=timestamp_ms,
                validity=ValidityReason.POSE_OUT_OF_RANGE, roll_radians=face.roll_radians,
            )

        if (
            left.validity is not ValidityReason.VALID
            or right.validity is not ValidityReason.VALID
        ):
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                validity=ValidityReason.INVALID_GEOMETRY,
            )
        if not eyes_are_open(
            left, right, threshold=self.config.min_eye_openness
        ):
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                validity=ValidityReason.BLINK,
            )

        try:
            fused = fuse_eyes(
                left,
                right,
                baseline_left_width_px=profile.base_left_iris_width,
                baseline_right_width_px=profile.base_right_iris_width,
            )
        except ValueError:
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                validity=ValidityReason.INVALID_GEOMETRY,
            )

        raw_signal = Point2D(fused.x, fused.y)
        yaw_delta = face.current_yaw - profile.base_yaw
        try:
            corrected_signal = apply_pdf_head_correction(
                fused,
                current_yaw=face.current_yaw,
                base_yaw=profile.base_yaw,
                k_cancel_x=profile.k_cancel_x,
                max_abs_delta=self.config.max_abs_yaw_delta,
            )
        except ValueError:
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                raw_signal=raw_signal,
                left_weight=fused.left_weight,
                right_weight=fused.right_weight,
                yaw_delta=yaw_delta,
                validity=ValidityReason.POSE_OUT_OF_RANGE,
                roll_radians=face.roll_radians,
            )

        try:
            screen_point = map_to_screen(
                corrected_signal, profile.mapping, self.config
            )
        except ValueError:
            self._skip_invalid(timestamp_ms)
            return self._result(
                started_at=started_at,
                timestamp_ms=timestamp_ms,
                raw_signal=raw_signal,
                corrected_signal=corrected_signal,
                left_weight=fused.left_weight,
                right_weight=fused.right_weight,
                yaw_delta=yaw_delta,
                validity=ValidityReason.MAPPING_OUT_OF_RANGE,
                roll_radians=face.roll_radians,
            )

        self._invalid_since_ms = None
        smoothed_point = self._ema.update(screen_point)
        return self._result(
            started_at=started_at,
            timestamp_ms=timestamp_ms,
            raw_signal=raw_signal,
            corrected_signal=corrected_signal,
            screen_point=screen_point,
            smoothed_point=smoothed_point,
            left_weight=fused.left_weight,
            right_weight=fused.right_weight,
            yaw_delta=yaw_delta,
            validity=ValidityReason.VALID,
            roll_radians=face.roll_radians,
        )
