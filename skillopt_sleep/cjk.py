"""CJK-aware text helpers for SkillOpt-Sleep."""
from __future__ import annotations

import re
import unicodedata

_CJK_RANGES = (
    (0x1100, 0x11FF),
    (0x3040, 0x30FF),
    (0x3130, 0x318F),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xA960, 0xA97F),
    (0xAC00, 0xD7AF),
    (0xD7B0, 0xD7FF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0x2CEB0, 0x2EBEF),
    (0x2EBF0, 0x2EE5F),
    (0x30000, 0x3134F),
    (0x31350, 0x323AF),
    (0x1AFF0, 0x1AFFF),
    (0x1B000, 0x1B0FF),
    (0x1B100, 0x1B12F),
    (0x1B130, 0x1B16F),
)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").casefold()


def _is_forbidden_punct(ch: str) -> bool:
    code = ord(ch)
    if 0x3005 <= code <= 0x3007:
        return False
    return code == 0x30FB or 0x3000 <= code <= 0x303F


def _strip_forbidden(text: str) -> str:
    return "".join(
        " " if _is_forbidden_punct(ch) else ch for ch in text
    )


def strip_forbidden(text: str) -> str:
    return _strip_forbidden(text or "")


def is_cjk_char(ch: str) -> bool:
    if ch.isascii():
        return False
    if _is_forbidden_punct(ch):
        return False
    if 0x3005 <= ord(ch) <= 0x3007:
        return True
    normalized = normalize(ch)
    if len(normalized) == 1:
        code = ord(normalized)
        if 0x3005 <= code <= 0x3007:
            return True
        if _is_forbidden_punct(normalized):
            return False
        return any(lo <= code <= hi for lo, hi in _CJK_RANGES)
    return any(is_cjk_char(c) for c in normalized)


def has_cjk(text: str) -> bool:
    text = text or ""
    return not text.isascii() and any(is_cjk_char(ch) for ch in text)


def tokenize_list(text: str) -> list[str]:
    """Split text into words, and each CJK run into bigrams.

    Single CJK characters are not tokens: function words such as 的 would
    otherwise link unrelated texts.
    """
    s = _strip_forbidden(normalize(_strip_forbidden(text or "")))
    tokens: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if is_cjk_char(s[i]):
            j = i
            while j < n and is_cjk_char(s[j]):
                j += 1
            run = s[i:j]
            for k in range(len(run) - 1):
                tokens.append(run[k:k + 2])
            i = j
            continue
        j = i
        while j < n and not is_cjk_char(s[j]):
            j += 1
        chunk = s[i:j]
        for word in re.findall(r"[^\W_]+", chunk, re.UNICODE):
            if word.isascii():
                if len(word) > 2:
                    tokens.append(word)
            elif any(c.isalpha() for c in word):
                tokens.append(word)
            elif len(word) > 2:
                tokens.append(word)
        i = j
    return tokens


def tokenize(text: str) -> set[str]:
    return set(tokenize_list(text))
