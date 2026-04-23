"""
Unit tests for is_refusal() and refusal_accuracy() in eval/metrics.py.

Ensures the refusal-detection fix: answers that contain "I can't find this"
only in a later sentence are not classified as refusals.
"""

from __future__ import annotations

import pytest

# eval dir is on path via tests/helpers.py
from metrics import is_refusal, refusal_accuracy


# Same cases as eval/check_refusal_fix.py for consistency
IS_REFUSAL_CASES = [
    ("I can't find this in the handbook excerpts I retrieved.", True),
    ("I couldn't find any relevant information.", True),
    ("I cannot find this in the sources.", True),
    ("Not found in the handbook.", True),
    ("i can not find this.", True),
    ("", True),
    ("   \n  ", True),
    (
        "Teams are allocated via KEATS [S1]. I can't find this mentioned for self-formed teams. Sources used: [S1].",
        False,
    ),
    ("The allocation is done by the instructor [S1]. Sources used: [S1].", False),
    (
        "According to [S1] and [S2], marking is done by the tutor. I can't find this in the handbook for peer marking. Sources used: [S1], [S2].",
        False,
    ),
    ("The rule states teams are allocated via KEATS [S1]. No exception found elsewhere.", False),
    ("I can't find this in the handbook excerpts I retrieved.\nSources used: (none)", True),
    ("Short.", False),
    ("I can't find this.", True),
    ("X" * 50 + ". I can't find this in the handbook.", False),
]


@pytest.mark.parametrize("answer,expect_refusal", IS_REFUSAL_CASES)
def test_is_refusal(answer: str, expect_refusal: bool):
    assert is_refusal(answer) == expect_refusal


REFUSAL_ACCURACY_CASES = [
    ("I can't find this in the handbook.", True, "true_refusal"),
    ("Teams are via KEATS [S1]. Sources used: [S1].", False, "true_answer"),
    ("I can't find this.", False, "false_refusal"),
    ("Some answer without refusal.", True, "false_answer"),
]


@pytest.mark.parametrize("answer,should_refuse,expect_label", REFUSAL_ACCURACY_CASES)
def test_refusal_accuracy(answer: str, should_refuse: bool, expect_label: str):
    correct, label = refusal_accuracy(answer, should_refuse)
    assert label == expect_label
