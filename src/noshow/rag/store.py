"""ChromaDB-backed passage store. Embeddings are computed here, not by Chroma."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from noshow.rag.settings import RagSettings

Embedder = Callable[[list[str]], list[list[float]]]


class IndexUnavailableError(RuntimeError):
    """The index is missing, empty, or was built with a different embedder."""


@dataclass(frozen=True)
class Hit:
    """One retrieved passage.

    Attributes:
        text: Passage text.
        title: Source title.
        url: Source URL.
        section: Heading the passage sits under (may be empty).
        distance: Cosine distance to the question (lower is closer).
    """

    text: str
    title: str
    url: str
    section: str
    distance: float


def make_embedder(backend: str = "default") -> tuple[Embedder, str]:
    """Create an embedder.

    Args:
        backend: ``default`` (Chroma's bundled ONNX MiniLM, downloaded on first use) or
            ``sentence-transformers`` (optional install).

    Returns:
        ``(embedder, name)``; the name is stored with the index to catch mismatches.

    Raises:
        ValueError: For an unknown backend.
        ImportError: If sentence-transformers is requested but not installed.
    """
    if backend == "default":
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        fn = DefaultEmbeddingFunction()
        return (lambda texts: [[float(x) for x in v] for v in fn(texts)]), "chroma-onnx-minilm"
    if backend == "sentence-transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        return (lambda texts: model.encode(texts).tolist()), "sentence-transformers-minilm"
    raise ValueError(f"Unknown embedding backend: {backend}")


class GuidanceStore:
    """A persistent Chroma collection of guidance passages."""

    def __init__(
        self,
        path: str | Path,
        embedder: Embedder,
        embedder_name: str,
        collection: str = "nice_guidance",
    ) -> None:
        """Open (creating if needed) the collection.

        Args:
            path: Folder for the persistent Chroma database.
            embedder: Function mapping texts to vectors.
            embedder_name: Label recorded in the collection and checked on query.
            collection: Collection name.
        """
        import chromadb
        from chromadb.config import Settings

        self._client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        self._name = collection
        self._embed = embedder
        self._embedder_name = embedder_name
        self._col = self._open()

    def _open(self) -> Any:
        return self._client.get_or_create_collection(
            self._name, metadata={"hnsw:space": "cosine", "embedder": self._embedder_name}
        )

    @classmethod
    def from_settings(cls, settings: RagSettings) -> GuidanceStore:
        """Open the store described by settings.

        Args:
            settings: Guidance-panel settings.

        Returns:
            The store.
        """
        embedder, name = make_embedder(settings.embed_backend)
        return cls(settings.chroma_dir, embedder, name, settings.collection)

    def reset(self) -> None:
        """Delete and recreate the collection."""
        self._client.delete_collection(self._name)
        self._col = self._open()

    def count(self) -> int:
        """Number of stored passages.

        Returns:
            Passage count.
        """
        return int(self._col.count())

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict[str, str]]) -> None:
        """Embed and store passages.

        Args:
            ids: Unique passage ids.
            texts: Passage texts.
            metadatas: One dict per passage with ``title``, ``url`` and ``section``.
        """
        if not ids:
            return
        self._col.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=self._embed(texts))

    def query(self, question: str, k: int = 4) -> list[Hit]:
        """Retrieve the passages closest to a question.

        Args:
            question: The user's question.
            k: Number of passages.

        Returns:
            Hits ordered nearest first.

        Raises:
            IndexUnavailableError: If the index is empty or built with another embedder.
        """
        if self.count() == 0:
            raise IndexUnavailableError(
                "The guidance index is empty. Build it with: python -m noshow.rag.ingest"
            )
        built_with = (self._col.metadata or {}).get("embedder")
        if built_with != self._embedder_name:
            raise IndexUnavailableError(
                f"The index was built with '{built_with}' but '{self._embedder_name}' is "
                "configured. Rebuild it or change NOSHOW_EMBED_BACKEND."
            )
        res = self._col.query(
            query_embeddings=self._embed([question]),
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(doc, meta["title"], meta["url"], meta.get("section", ""), float(dist))
            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            )
        ]
