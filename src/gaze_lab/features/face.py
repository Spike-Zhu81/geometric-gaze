from collections.abc import Sequence
from math import atan2, cos, sin

from gaze_lab.contracts import FaceFeatures, FrameSize, Point2D
from gaze_lab.features.axes import eye_axis
from gaze_lab.features.indices import LEFT_IRIS, RIGHT_IRIS


def extract_face_features(
    points: Sequence[Point2D], *, nose_index: int, frame_size: FrameSize | None = None
) -> FaceFeatures:
    """Calculate the normalized horizontal face direction proxy."""
    if not points:
        raise ValueError("face landmarks are empty")
    if nose_index < 0 or nose_index >= len(points):
        raise ValueError("nose index is outside the face landmarks")

    roll = 0.0
    if frame_size is not None:
        axes = [eye_axis(points[i.eye_corner_a], points[i.eye_corner_b], frame_size)
                for i in (LEFT_IRIS, RIGHT_IRIS)]
        roll = atan2(sum(u[1] for u in axes), sum(u[0] for u in axes))
        c, s = cos(roll), sin(roll)
        # Undo in-plane rotation before measuring the horizontal nose offset.
        # Normalized image coordinates cannot be rotated directly on non-square frames.
        pixels = [((p.x - 0.5) * frame_size.width, (p.y - 0.5) * frame_size.height)
                  for p in points]
        points = tuple(Point2D(0.5 + (c*x + s*y) / frame_size.width,
                               0.5 + (-s*x + c*y) / frame_size.height)
                       for x, y in pixels)
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    face_width = max(xs) - min(xs)
    face_height = max(ys) - min(ys)
    if face_width <= 0.0 or face_height <= 0.0:
        raise ValueError("face dimensions must be positive")

    centroid = Point2D(sum(xs) / len(xs), sum(ys) / len(ys))
    current_yaw = (points[nose_index].x - centroid.x) / face_width
    return FaceFeatures(centroid, face_width, face_height, current_yaw, roll)
