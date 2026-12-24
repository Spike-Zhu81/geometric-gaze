from math import hypot

from gaze_lab.contracts import FrameSize, Point2D


def eye_axis(a: Point2D, b: Point2D, frame: FrameSize) -> tuple[float, float]:
    """Pixel-space unit vector oriented image-right regardless of corner order."""
    dx, dy = (b.x - a.x) * frame.width, (b.y - a.y) * frame.height
    length = hypot(dx, dy)
    if length <= 0:
        raise ValueError("degenerate eye axis")
    if dx < 0 or (dx == 0 and dy < 0):
        dx, dy = -dx, -dy
    return dx / length, dy / length
