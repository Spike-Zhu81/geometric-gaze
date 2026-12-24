from gaze_lab.contracts import EyeFeatures


def eyes_are_open(
    left: EyeFeatures, right: EyeFeatures, *, threshold: float
) -> bool:
    return left.openness >= threshold and right.openness >= threshold
