from __future__ import annotations

import re
import string
from collections import Counter


_NUMERIC_CHARS = set("0123456789.-")
# A decimal number token, optionally signed and with a percent sign: "-.50", "12.50%".
_DECIMAL_RE = re.compile(r"(-?)(\d*)\.(\d+)(%?)")


def _canonical_number(token: str) -> str:
    """Write a decimal number one way: "1234.00" -> "1234", "5.20" -> "5.2", ".5" -> "0.5"."""
    match = _DECIMAL_RE.fullmatch(token)
    if not match:
        return token
    sign, whole, fraction, percent = match.groups()
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    return f"{sign}{whole}{'.' + fraction if fraction else ''}{percent}"


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    # PDF-extracted tables often write a negative sign as U+2212 (minus sign).
    text = text.replace("\u2212", "-")
    if re.fullmatch(r"\[[\d,.%+\s-]+\]", text):
        # In numeric lists commas separate values unless they group thousands.
        text = re.sub(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d)", lambda m: m.group().replace(",", ""), text)
        text = text.replace(",", " ")
    else:
        text = text.replace(",", "")
    text = "".join(ch for ch in text if ch not in string.punctuation or ch in _NUMERIC_CHARS or ch == "%")
    # "." is kept for decimals; a period not followed by a digit is sentence punctuation.
    text = re.sub(r"\.(?!\d)", "", text)
    text = re.sub(r"\b(million|millions|billion|billions|dollars|dollar|nominal)\b", " ", text)
    # Equal numbers compare equal however many trailing zeros they are written with.
    text = " ".join(_canonical_number(token) for token in text.split())
    return text


def exact_match(prediction: str, gold: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(gold) else 0.0


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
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
