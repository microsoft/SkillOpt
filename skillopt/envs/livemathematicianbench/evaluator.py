"""LiveMathematicianBench evaluation helpers."""
from __future__ import annotations

import re


def extract_answer(text: str) -> str:
    # The body may not contain another "<answer>", so an opening tag mentioned in the
    # reasoning before the real answer is not captured (as in the DocVQA evaluator).
    matches = re.findall(r"<answer>((?:(?!<answer>).)*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return text.strip()


# LaTeX \boxed{...} with no nested braces, as math-tuned models often write the final choice.
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def _unbox(answer: str) -> str:
    """Return the content of the last ``\\boxed{...}`` in ``answer``, or ``answer`` unchanged."""
    matches = _BOXED_RE.findall(answer)
    return matches[-1].strip() if matches else answer


def normalize_label(text: str) -> str:
    """Normalize a choice label, accepting ``B``, ``B.``, ``(B)``, ``[B]`` and ``**B**``."""
    return str(text).strip().strip("*").strip().lstrip("([").upper().rstrip(".):]")


# Labels that are also English words, so an unmarked one may just start a sentence.
_WORD_LABELS = {"A", "I"}
_LABEL_FOLLOWUP_RE = re.compile(r"(?:is|because|since)\b|[-\u2013\u2014]", re.IGNORECASE)
# Only an uppercase letter standing alone is a label here: "B or a similar choice" has the word "a".
_SECOND_LABEL_RE = re.compile(r"(?:(?i:or|and)\s+|[/|]\s*)[(\[*]*([A-Z])[)\].:*,;?!]*(?!\S)")


def _leading_label(answer: str, choices: list[dict]) -> str:
    """Return the label that ``answer`` starts with, as in ``(B) 3``, or ``""`` if there is none."""
    first, rest = (answer.split(maxsplit=1) + ["", ""])[:2]
    label = normalize_label(first)
    texts = {
        normalize_label(choice.get("label", "")): str(choice.get("text", "")).strip()
        for choice in choices
    }
    if label not in texts:
        return ""
    if rest.rstrip(".").lower() == texts[label].rstrip(".").lower():
        return label

    # "A or B" and "A / B" do not commit to a choice.
    second = _SECOND_LABEL_RE.match(rest)
    if second and second.group(1) in texts.keys() - {label}:
        return ""
    # "A finite group ..." and "I think ..." start with a word, not a label, and "a is prime"
    # and "i - 1" with a variable.
    if label in _WORD_LABELS and first.isalpha() and (
        first.islower() or not _LABEL_FOLLOWUP_RE.match(rest)
    ):
        return ""
    return label


def parse_choice_label(prediction_text: str, choices: list[dict]) -> str:
    answer = _unbox(extract_answer(prediction_text))
    label = normalize_label(answer)
    valid_labels = {normalize_label(choice.get("label", "")) for choice in choices}
    if label in valid_labels:
        return label

    answer_lower = answer.lower()
    for choice in choices:
        choice_label = normalize_label(choice.get("label", ""))
        choice_text = str(choice.get("text", "")).strip()
        if choice_text and choice_text.lower() == answer_lower:
            return choice_label

    return _leading_label(answer, choices) or label


def evaluate(prediction_text: str, correct_choice: dict, choices: list[dict]) -> dict:
    predicted_label = parse_choice_label(prediction_text, choices)
    correct_label = normalize_label(correct_choice.get("label", ""))
    predicted_text = ""
    correct_text = str(correct_choice.get("text", "")).strip()

    for choice in choices:
        if normalize_label(choice.get("label", "")) == predicted_label:
            predicted_text = str(choice.get("text", "")).strip()
            break

    is_correct = float(predicted_label == correct_label)
    return {
        "em": is_correct,
        "f1": is_correct,
        "sub_em": is_correct,
        "predicted_answer": predicted_label or extract_answer(prediction_text),
        "predicted_label": predicted_label,
        "predicted_text": predicted_text,
        "correct_label": correct_label,
        "correct_text": correct_text,
    }
