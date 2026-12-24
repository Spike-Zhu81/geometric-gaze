from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IrisIndices:
    center: int
    horizontal_a: int
    horizontal_b: int
    vertical_a: int
    vertical_b: int
    upper_lid: int
    lower_lid: int
    eye_corner_a: int
    eye_corner_b: int


# MediaPipe Face Mesh refined-landmark indices. The names follow the subject's
# anatomical left/right, not the camera image's left/right.
RIGHT_IRIS = IrisIndices(
    center=468,
    horizontal_a=469,
    horizontal_b=471,
    vertical_a=470,
    vertical_b=472,
    upper_lid=159,
    lower_lid=145,
    eye_corner_a=33,
    eye_corner_b=133,
)

LEFT_IRIS = IrisIndices(
    center=473,
    horizontal_a=474,
    horizontal_b=476,
    vertical_a=475,
    vertical_b=477,
    upper_lid=386,
    lower_lid=374,
    eye_corner_a=362,
    eye_corner_b=263,
)

NOSE_TIP_INDEX = 1
EXPECTED_LANDMARK_COUNT = 478
