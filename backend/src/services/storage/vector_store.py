"""
Thin ChromaDB wrapper over backend/vector_db/, used for baseline flat-chunk
retrieval - which the paper's experiments need anyway, as the "flat-chunk
RAG" baseline the graph-retrieval approach (services.retrieval) is
compared against on cross-page questions.
"""
from __future__ import annotations

from utils.config import Settings, get_settings

try:
    import chromadb
except ImportError:  # pragma: no cover - optional dependency, see requirements.txt
    chromadb = None


def _require_chromadb() -> None:
    if chromadb is None:
        raise RuntimeError("chromadb is required for the flat-chunk baseline store (see backend/requirements.txt).")


class VectorStore:
    """One Chroma collection per document, named by document_id, so
    baseline retrieval can be scoped to a single document the same way
    graph retrieval is."""

    def __init__(self, settings: Settings | None = None):
        _require_chromadb()
        self.settings = settings or get_settings()
        self._client = chromadb.PersistentClient(path=self.settings.vector_db_dir)

    def _collection(self, document_id: str):
        return self._client.get_or_create_collection(name=f"doc-{document_id}")

    def add_chunks(self, document_id: str, chunk_ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        self._collection(document_id).add(ids=chunk_ids, documents=texts, metadatas=metadatas)

    def query(self, document_id: str, query_text: str, top_k: int = 5) -> dict:
        return self._collection(document_id).query(query_texts=[query_text], n_results=top_k)
