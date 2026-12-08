"""Text helpers."""


def count_vowels(s):
    vowels = "aeiouAEIOU"
    count = 0
    for i in range(len(s)):
        if s[i] in vowels:
            count += 1
    return count
