from gaze_lab.contracts import Point2D


class Ema2D:
    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._state: Point2D | None = None

    def update(self, point: Point2D) -> Point2D:
        if self._state is None:
            self._state = point
        else:
            self._state = Point2D(
                self.alpha * point.x + (1.0 - self.alpha) * self._state.x,
                self.alpha * point.y + (1.0 - self.alpha) * self._state.y,
            )
        return self._state

    def skip(self) -> None:
        return None

    def reset(self) -> None:
        self._state = None
