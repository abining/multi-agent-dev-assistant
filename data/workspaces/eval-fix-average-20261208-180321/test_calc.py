from calc import average


def test_average_basic():
    assert average([1, 2, 3]) == 2.0


def test_average_single():
    assert average([10]) == 10.0


def test_average_even():
    assert average([2, 4]) == 3.0
