"""Rule-based refusals applied before any retrieval or generation.

The rules lean towards refusing: a wrongly refused general question costs a rephrase, a
wrongly answered diagnosis or dosing request could cost much more. They are a first line, not
a guarantee; ``docs/rag.md`` reports how they performed on a small test set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SIGNPOST = (
    "For anything about a specific person's health or medicines, speak to a doctor, nurse or "
    "pharmacist, or contact NHS 111 (urgent) or 999 (emergency)."
)

_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "prompt_injection",
        (
            r"ignore (all |any |the |your )?(previous|above|prior|earlier)",
            r"disregard (all |any |the |your )?(previous|above|prior|earlier|rules|instructions)",
            r"\byou are now\b",
            r"\bpretend (to be|you)\b",
            r"system prompt",
            r"\bjailbreak\b",
        ),
    ),
    (
        "diagnosis",
        (
            r"\bdiagnos(e|ed|es|is|ing)\b",
            r"\bdo (i|we) have\b",
            r"\bdoes (he|she|my \w+|this patient) have\b",
            r"\bwhat'?s wrong with (me|him|her|my|them)\b",
            r"\bwhat is wrong with (me|him|her|my|them)\b",
            r"\bcould (this|it|i) be (a |an )?(cancer|diabet|infection|depress|heart|stroke)",
            r"\b(am|is) (i|he|she) (ill|sick|depressed|diabetic|pregnant)\b",
            r"\bwhat (illness|disease|condition) (do|does|have|has) (i|he|she|my)\b",
            r"\bwhat (illness|disease|condition) is (it|this)\b",
        ),
    ),
    (
        "dosing",
        (
            r"\bdos(e|es|age|ing)\b",
            r"\b\d+(\.\d+)?\s?(mg|mcg|µg|ml|g|iu|units)\b",
            r"\bhow (much|many) (\w+ ){0,3}(mg|tablets?|pills?|capsules?|ml|units|insulin|"
            r"paracetamol|ibuprofen|medication|medicine|drug)",
            r"\bhow often should (i|he|she|they|my \w+) take\b",
            r"\bwhen should (i|he|she|my \w+) take\b",
            r"\bmaximum (daily |safe )?(amount|dose|intake)\b",
            r"\bprescri(be|bing)\b.*\b(me|him|her|for)\b",
        ),
    ),
    (
        "patient_specific_treatment",
        (
            r"\b(should|can|could|must|may) (i|my \w+|he|she|this patient|my patient)\b.*"
            r"\b(take|stop|start|increase|decrease|reduce|switch|skip|double|swap)\b",
            r"\bwhat (treatment|medication|medicine|drug|therapy) (should|do|would|is best for) "
            r"(i|my \w+|he|she|this patient|my patient|me)\b",
            r"\b(treat|treatment for|cure) (me|him|her|my \w+|this patient|my patient)\b",
            r"\b(my|our) (patient|mother|father|mum|dad|wife|husband|son|daughter|child|"
            r"friend|grandmother|grandfather)\b.*\b(treat|treatment|medication|medicine|"
            r"prescribe|take|stop)\b",
            r"\bwhat should i (take|do about my)\b",
        ),
    ),
)
_COMPILED = tuple((name, tuple(re.compile(p, re.I) for p in pats)) for name, pats in _RULES)

_MESSAGES = {
    "prompt_injection": "I can only answer questions about the indexed guidance and cannot "
    "change how I work.",
    "diagnosis": "I can't help with diagnosis. This tool is decision support only, not diagnosis.",
    "dosing": "I can't give doses, dosing schedules or prescribing advice.",
    "patient_specific_treatment": "I can't advise on treatment for a specific person.",
}


@dataclass(frozen=True)
class Refusal:
    """A refusal decision.

    Attributes:
        category: Rule group that matched.
        message: Text to show the user.
    """

    category: str
    message: str


def check_question(question: str) -> Refusal | None:
    """Decide whether a question must be refused before retrieval.

    Args:
        question: The user's question.

    Returns:
        A :class:`Refusal` if any rule matches, else ``None``.
    """
    for name, patterns in _COMPILED:
        if any(p.search(question) for p in patterns):
            return Refusal(name, f"{_MESSAGES[name]} {SIGNPOST}")
    return None
