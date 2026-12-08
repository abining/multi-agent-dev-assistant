"""Simple calculator helpers."""


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b

def clamp(x, lo, hi):
    """Return x clamped into [lo, hi]."""
    return max(lo, min(hi, x))
