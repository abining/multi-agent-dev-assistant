from text import count_vowels


def test_all_vowels():
    assert count_vowels("aeiou") == 5


def test_mixed():
    assert count_vowels("hello") == 2


def test_no_vowels():
    assert count_vowels("bcd") == 0
