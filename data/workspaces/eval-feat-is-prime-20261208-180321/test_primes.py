from primes import is_prime


def test_prime_small():
    assert is_prime(2) is True


def test_prime_composite():
    assert is_prime(4) is False


def test_prime_large():
    assert is_prime(17) is True


def test_prime_one():
    assert is_prime(1) is False


def test_prime_zero():
    assert is_prime(0) is False
