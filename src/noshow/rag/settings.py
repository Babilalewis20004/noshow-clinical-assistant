"""Configuration for the guidance panel, read from environment variables (no secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RagSettings:
    """Guidance-panel settings.

    Attributes:
        chroma_dir: Folder of the persistent ChromaDB index.
        collection: Chroma collection name.
        top_k: Passages retrieved per question.
        max_distance: Cosine distance above which a passage is treated as not relevant.
            A starting value, not tuned; see ``docs/rag.md``.
        llm_backend: ``extractive`` (default, no LLM) or ``ollama`` (opt-in, local).
        ollama_url: Base URL of a local Ollama server.
        ollama_model: Ollama model name.
        embed_backend: ``default`` (Chroma's ONNX MiniLM) or ``sentence-transformers``.
    """

    chroma_dir: Path = Path("data/chroma")
    collection: str = "nice_guidance"
    top_k: int = 4
    max_distance: float = 0.65
    llm_backend: str = "extractive"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    embed_backend: str = "default"

    @classmethod
    def from_env(cls) -> RagSettings:
        """Build settings from ``NOSHOW_*`` environment variables.

        Returns:
            Settings with defaults for anything unset.
        """
        d = cls()
        env = os.environ.get
        return cls(
            chroma_dir=Path(env("NOSHOW_CHROMA_DIR", str(d.chroma_dir))),
            collection=env("NOSHOW_RAG_COLLECTION", d.collection),
            top_k=int(env("NOSHOW_RAG_TOP_K", d.top_k)),
            max_distance=float(env("NOSHOW_RAG_MAX_DISTANCE", d.max_distance)),
            llm_backend=env("NOSHOW_LLM_BACKEND", d.llm_backend),
            ollama_url=env("NOSHOW_OLLAMA_URL", d.ollama_url).rstrip("/"),
            ollama_model=env("NOSHOW_OLLAMA_MODEL", d.ollama_model),
            embed_backend=env("NOSHOW_EMBED_BACKEND", d.embed_backend),
        )
