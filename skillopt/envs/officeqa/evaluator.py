from __future__ import annotations

import re
import string
from collections import Counter


_NUMERIC_CHARS = set("0123456789.-")
# A decimal number token, optionally signed and with a percent sign: "-.50", "12.50%".
_DECIMAL_RE = re.compile(r"(-?)(\d*)\.(\d+)(%?)")
# An answer that is one unsigned amount in brackets: "(1,234)", "$(5.2) million", "(12.5%)".
_AFTER_AMOUNT = r"(?: ?%)?(?: ?(?:thousand|million|billion|trillion|nominal|dollar)s?\b)*"
# Commas must group thousands, so "(1,2)" is not an amount.
_UNSIGNED_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"
_BRACKETED_AMOUNT_RE = re.compile(rf"\$? ?\( ?\$? ?({_UNSIGNED_NUMBER})({_AFTER_AMOUNT}) ?\)({_AFTER_AMOUNT}) ?\.?")
_BRACKETED_YEAR_RE = re.compile(r"\( ?(?:19|20)\d\d ?\) ?\.?")
_SCALE_RE = re.compile(r"\b(million|billion)s?\b")


def _canonical_number(token: str) -> str:
    """Write a decimal number one way: "1234.00" -> "1234", "5.20" -> "5.2", ".5" -> "0.5"."""
    match = _DECIMAL_RE.fullmatch(token)
    if not match:
        return token
    sign, whole, fraction, percent = match.groups()
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    return f"{sign}{whole}{'.' + fraction if fraction else ''}{percent}"


def _bracketed_amount_to_negative(text: str) -> str:
    """Write an accounting negative with a minus sign: "(1,234)" -> "-1,234".

    A bare year such as "(2019)" and a zero keep their value.
    """
    compact = " ".join(text.split())
    match = _BRACKETED_AMOUNT_RE.fullmatch(compact)
    if not match or _BRACKETED_YEAR_RE.fullmatch(compact):
        return text
    number, inside, outside = match.groups()
    if not number.strip("0,."):
        return text
    return f"-{number}{inside}{outside}"


def normalize_answer(text: str, *, keep_scale: bool = False) -> str:
    text = text.lower().strip()
    # PDF-extracted tables often write a negative sign as U+2212 (minus sign).
    text = text.replace("\u2212", "-")
    text = _bracketed_amount_to_negative(text)
    if re.fullmatch(r"\[[\d,.%+\s-]+\]", text):
        # In numeric lists commas separate values unless they group thousands.
        text = re.sub(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d)", lambda m: m.group().replace(",", ""), text)
        text = text.replace(",", " ")
    else:
        text = text.replace(",", "")
    text = "".join(ch for ch in text if ch not in string.punctuation or ch in _NUMERIC_CHARS or ch == "%")
    # "." is kept for decimals; a period not followed by a digit is sentence punctuation.
    text = re.sub(r"\.(?!\d)", "", text)
    text = re.sub(r"\b(dollars|dollar|nominal)\b", " ", text)
    text = _SCALE_RE.sub(r" \1 " if keep_scale else " ", text)
    # Equal numbers compare equal however many trailing zeros they are written with.
    text = " ".join(_canonical_number(token) for token in text.split())
    return text


def _words_with_scale(text: str) -> list[tuple[str, str]]:
    """Pair each word with the scale after it: "1 million 2" -> [("1", "million"), ("2", "")]."""
    pairs = [("", "")]
    for token in text.split():
        if _SCALE_RE.fullmatch(token):
            pairs[-1] = (pairs[-1][0], token)
        else:
            pairs.append((token, ""))
    return pairs


def _scales_conflict(pred_text: str, gold_text: str) -> bool:
    """Whether two answers, normalized with their scales kept, disagree on a scale."""
    pred_scales, gold_scales = set(_SCALE_RE.findall(pred_text)), set(_SCALE_RE.findall(gold_text))
    if not pred_scales or not gold_scales:
        return False
    if pred_scales.isdisjoint(gold_scales):
        return True
    # Line up equal amounts, in whatever order they are listed, and compare their scales.
    pred_pairs = sorted(_words_with_scale(pred_text), key=lambda pair: pair[0])
    gold_pairs = sorted(_words_with_scale(gold_text), key=lambda pair: pair[0])
    if [word for word, _ in pred_pairs] != [word for word, _ in gold_pairs]:
        return False
    return any(pred and gold and pred != gold for (_, pred), (_, gold) in zip(pred_pairs, gold_pairs))


def _normalize_pair(prediction: str, gold: str) -> tuple[str, str]:
    """Normalize both answers, keeping the scale words when the two sides disagree.

    ``normalize_answer`` drops "million" and "billion" so that an amount with a
    scale still matches the same amount without one. When both name a scale, the
    scales must agree.
    """
    pred_text = normalize_answer(prediction, keep_scale=True)
    gold_text = normalize_answer(gold, keep_scale=True)
    if _scales_conflict(pred_text, gold_text):
        return pred_text, gold_text
    return normalize_answer(prediction), normalize_answer(gold)


def exact_match(prediction: str, gold: str) -> float:
    pred_text, gold_text = _normalize_pair(prediction, gold)
    return 1.0 if pred_text == gold_text else 0.0


def token_f1(prediction: str, gold: str) -> float:
    pred_text, gold_text = _normalize_pair(prediction, gold)
    pred_tokens, gold_tokens = pred_text.split(), gold_text.split()
    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    precision = n_common / len(pred_tokens)
    recall = n_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate(prediction: str, gold: str) -> dict:
    em = exact_match(prediction, gold)
    f1 = token_f1(prediction, gold)
    return {
        "em": em,
        "f1": f1,
        "predicted_answer": prediction.strip(),
        "gold_answer": gold,
    }
