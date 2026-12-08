from calc import find_max


def test_max_basic():
    assert find_max([1, 5, 3]) == 5


def test_max_negative():
    assert find_max([-2, -1, -5]) == -1


def test_max_single():
    assert find_max([7]) == 7
