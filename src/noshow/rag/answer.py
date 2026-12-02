"""Question answering with citations and guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from noshow.rag.guardrails import check_question
from noshow.rag.llm import NOT_FOUND_TOKEN, Generator, cited_numbers
from noshow.rag.settings import RagSettings
from noshow.rag.store import GuidanceStore, Hit, IndexUnavailableError

NOT_FOUND_TEXT = "Not found in the indexed guidance."
Status = Literal["answered", "refused", "not_found", "unavailable"]


@dataclass(frozen=True)
class Citation:
    """A cited source.

    Attributes:
        title: Source title.
        url: Source URL.
    """

    title: str
    url: str


@dataclass(frozen=True)
class Answer:
    """Result of one question.

    Attributes:
        status: ``answered``, ``refused``, ``not_found`` or ``unavailable``.
        text: Text to show the user.
        citations: Sources behind an ``answered`` result (empty otherwise).
        reason: Machine-readable reason (refusal category, ``below_relevance_cutoff``, ...).
        distances: Cosine distances of the retrieved passages, for evaluation.
    """

    status: Status
    text: str
    citations: tuple[Citation, ...] = ()
    reason: str = ""
    distances: tuple[float, ...] = field(default=())


def _unique_citations(hits: list[Hit]) -> tuple[Citation, ...]:
    seen: dict[str, Citation] = {}
    for h in hits:
        seen.setdefault(h.url, Citation(h.title, h.url))
    return tuple(seen.values())


def ask(
    question: str,
    store: GuidanceStore,
    generator: Generator,
    settings: RagSettings | None = None,
) -> Answer:
    """Answer one question from the indexed guidance, or decline.

    Order: empty check, refusal rules, retrieval, relevance cutoff, generation, citation
    check. An answer is only returned with at least one citation.

    Args:
        question: The user's question.
        store: Passage store.
        generator: Answer generator.
        settings: Settings (relevance cutoff and top-k); defaults to the environment.

    Returns:
        The :class:`Answer`.
    """
    settings = settings or RagSettings.from_env()
    if not question.strip():
        return Answer("refused", "Please enter a question.", reason="empty")
    refusal = check_question(question)
    if refusal:
        return Answer("refused", refusal.message, reason=refusal.category)
    try:
        hits = store.query(question, settings.top_k)
    except IndexUnavailableError as exc:
        return Answer("unavailable", str(exc), reason="index_unavailable")
    distances = tuple(h.distance for h in hits)
    relevant = [h for h in hits if h.distance <= settings.max_distance]
    if not relevant:
        return Answer(
            "not_found", NOT_FOUND_TEXT, reason="below_relevance_cutoff", distances=distances
        )
    try:
        text = generator.generate(question, relevant)
    except RuntimeError as exc:
        return Answer("unavailable", str(exc), reason="generator_error", distances=distances)
    if NOT_FOUND_TOKEN in text:
        return Answer(
            "not_found", NOT_FOUND_TEXT, reason="generator_not_found", distances=distances
        )
    used = cited_numbers(text, len(relevant))
    if not used:
        return Answer("not_found", NOT_FOUND_TEXT, reason="no_citation", distances=distances)
    cites = _unique_citations([relevant[i - 1] for i in used])
    return Answer("answered", text, cites, reason="ok", distances=distances)
