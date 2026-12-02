"""One-call entry point used by the UI. Runs in the UI process (see ``docs/rag.md``)."""

from __future__ import annotations

from functools import lru_cache

from noshow.rag.answer import Answer, ask
from noshow.rag.llm import Generator, make_generator
from noshow.rag.settings import RagSettings
from noshow.rag.store import GuidanceStore


@lru_cache(maxsize=1)
def _components() -> tuple[GuidanceStore, Generator, RagSettings]:
    settings = RagSettings.from_env()
    return GuidanceStore.from_settings(settings), make_generator(settings), settings


def answer_question(question: str) -> Answer:
    """Answer a question using the environment-configured index and generator.

    Args:
        question: The user's question.

    Returns:
        The :class:`~noshow.rag.answer.Answer`.
    """
    store, generator, settings = _components()
    return ask(question, store, generator, settings)
