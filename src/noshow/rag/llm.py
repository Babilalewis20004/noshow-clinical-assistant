"""Answer generators. The default is extractive (no LLM); Ollama is opt-in and local."""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from noshow.rag.settings import RagSettings
from noshow.rag.store import Hit

NOT_FOUND_TOKEN = "NOT_FOUND"
MAX_PASSAGE_CHARS = 600
_CITE = re.compile(r"\[(\d+)\]")


class Generator(Protocol):
    """Turns retrieved passages into answer text containing ``[n]`` citation markers."""

    def generate(self, question: str, hits: list[Hit]) -> str:
        """Produce answer text.

        Args:
            question: The user's question.
            hits: Relevant passages, numbered from 1 in order.

        Returns:
            Answer text citing passages as ``[n]``, or ``NOT_FOUND``.
        """
        ...


def cited_numbers(text: str, n_hits: int) -> list[int]:
    """Find valid ``[n]`` markers in text.

    Args:
        text: Answer text.
        n_hits: Number of passages available.

    Returns:
        Sorted unique 1-based passage numbers that exist.
    """
    return sorted({int(m) for m in _CITE.findall(text) if 1 <= int(m) <= n_hits})


class ExtractiveGenerator:
    """Quotes the retrieved passages. No model, so it cannot invent content."""

    def generate(self, question: str, hits: list[Hit]) -> str:
        """Quote the top passages with citation markers.

        Args:
            question: The user's question (unused).
            hits: Relevant passages.

        Returns:
            Text listing up to three passages as ``[n] ...``.
        """
        lines = ["Relevant passages from the indexed guidance (quoted, not interpreted):"]
        for i, h in enumerate(hits[:3], start=1):
            text = (
                h.text if len(h.text) <= MAX_PASSAGE_CHARS else h.text[:MAX_PASSAGE_CHARS] + "..."
            )
            lines.append(f"[{i}] {text}")
        return "\n\n".join(lines)


class OllamaGenerator:
    """Calls a local Ollama server. Opt-in; nothing leaves the machine by default."""

    def __init__(
        self, url: str, model: str, client: httpx.Client | None = None, timeout: float = 120.0
    ) -> None:
        """Configure the generator.

        Args:
            url: Ollama base URL.
            model: Model name.
            client: Optional ``httpx.Client`` (used by tests).
            timeout: Request timeout in seconds.
        """
        self._url = url.rstrip("/")
        self._model = model
        self._client = client
        self._timeout = timeout

    def generate(self, question: str, hits: list[Hit]) -> str:
        """Ask the model to answer only from the passages.

        Args:
            question: The user's question.
            hits: Relevant passages.

        Returns:
            Model text. Callers must still check it for citations.

        Raises:
            RuntimeError: If Ollama is unreachable or returns an error.
        """
        context = "\n\n".join(f"[{i}] ({h.title}) {h.text}" for i, h in enumerate(hits, start=1))
        prompt = (
            "You answer questions about patient engagement guidance using ONLY the numbered "
            "passages below. Cite passages as [1], [2]. Never give a diagnosis, a dose, or "
            "treatment advice for a specific person. If the passages do not answer the "
            f"question, reply with exactly {NOT_FOUND_TOKEN}.\n\nPassages:\n{context}\n\n"
            f"Question: {question}\nAnswer:"
        )
        body = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            if self._client is not None:
                resp = self._client.post(f"{self._url}/api/generate", json=body)
            else:
                resp = httpx.post(f"{self._url}/api/generate", json=body, timeout=self._timeout)
            resp.raise_for_status()
            return str(resp.json()["response"]).strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise RuntimeError(f"Ollama request failed: {exc.__class__.__name__}") from exc


def make_generator(settings: RagSettings) -> Generator:
    """Create the configured generator.

    Args:
        settings: Guidance-panel settings.

    Returns:
        The extractive generator unless ``llm_backend`` is ``ollama``.

    Raises:
        ValueError: For an unknown backend.
    """
    if settings.llm_backend == "extractive":
        return ExtractiveGenerator()
    if settings.llm_backend == "ollama":
        return OllamaGenerator(settings.ollama_url, settings.ollama_model)
    raise ValueError(f"Unknown LLM backend: {settings.llm_backend}")
