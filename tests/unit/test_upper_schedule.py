from collections import Counter
from importlib import import_module, util

from gaze_lab.contracts import Point2D


def upper_module():
    name = 'gaze_lab.session.upper_schedule'
    assert util.find_spec(name) is not None, 'upper diagnostic schedule is missing'
    return import_module(name)


def test_schedule_alternates_unique_visits_at_existing_coordinates():
    upper = upper_module()
    schedule = upper.build_upper_schedule(seed=17)
    assert upper.UPPER_PROTOCOL_ID == 'upper-center-v1'
    assert isinstance(schedule, tuple)
    assert len(schedule) == 19
    assert [(target.name, target.repetition) for target in schedule[::2]] == [
        ('center', index) for index in range(10)
    ]
    expected_coordinates = {
        'center': Point2D(.5, .5),
        'top_left': Point2D(0, 0),
        'top_center': Point2D(.5, 0),
        'top_right': Point2D(1, 0),
    }
    assert Counter(target.name for target in schedule[1::2]) == {
        name: 3 for name in expected_coordinates if name != 'center'
    }
    assert all(target.normalized == expected_coordinates[target.name] for target in schedule)
    assert len({(target.name, target.repetition) for target in schedule}) == len(schedule)


def test_initial_order_is_seeded_and_rotated_across_blocks():
    build = upper_module().build_upper_schedule
    first_orders = set()
    for seed in range(8):
        schedule = build(seed=seed)
        assert schedule == build(seed=seed)
        upper_visits = schedule[1::2]
        names = tuple(target.name for target in upper_visits)
        first = names[:3]
        first_orders.add(first)
        for block in range(3):
            assert names[3 * block:3 * block + 3] == first[block:] + first[:block]
            assert {target.repetition for target in upper_visits[3 * block:3 * block + 3]} == {block}
    assert len(first_orders) > 1
