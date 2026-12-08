from mathx import gcd


def test_gcd_basic():
    assert gcd(12, 8) == 4


def test_gcd_coprime():
    assert gcd(7, 5) == 1


def test_gcd_zero():
    assert gcd(0, 5) == 5


def test_gcd_larger():
    assert gcd(18, 24) == 6
