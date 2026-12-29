"""Small shared helpers for parsing structured JSON outputs from LLMs."""

from __future__ import annotations

import json
import math


def extract_json_object(text: str) -> dict | None:
    """Return the first balanced JSON object spanning ``{...}`` in ``text``, or None.

    Accepts responses wrapped in prose or markdown code fences by slicing from
    the first ``{`` to the last ``}``.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_unit_score(value: object, *, clamp: bool = False) -> float | None:
    """Coerce a parsed JSON value to a finite float in ``[0, 1]``, or None.

    When ``clamp`` is True, finite out-of-range values are clamped to ``[0, 1]``;
    otherwise they return None. Booleans and non-finite values always return None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        score = float(value.strip()) if isinstance(value, str) else float(value)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(score):
        return None
    if clamp:
        return max(0.0, min(1.0, score))
    return score if 0.0 <= score <= 1.0 else None
