import re
import unicodedata
from typing import List


def kata_to_hira(text: str) -> str:
    """Convert full-width katakana to hiragana for ASR-robust lexical matching."""
    return "".join(
        chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in text
    )


def char_ngrams(text: str, ns=(2, 3)) -> List[str]:
    """Morphology-free Japanese character n-gram tokenizer with NFKC + kata->hira."""
    norm = kata_to_hira(
        re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).lower())
    )
    toks = [
        norm[i : i + n]
        for n in ns
        for i in range(max(0, len(norm) - n + 1))
    ]
    return toks if toks else ["_empty_"]


def check_robot_condition(condition: str, state: dict) -> bool:
    """Evaluate physical state preconditions after candidate scoring."""
    if condition == "always":
        return True
    if condition == "paused == true":
        return bool(state.get("paused", False))
    if condition == "holding == false":
        return not bool(state.get("holding", False))
    if condition == "holding == true":
        return bool(state.get("holding", False))
    if condition == "has_appliance == true":
        return bool(state.get("has_appliance", False))
    return True
