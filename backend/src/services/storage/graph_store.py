"""
Persists DocumentGraph objects to backend/graph_store/<document_id>.json so
a document only needs parsing + graph construction (and, once trained,
distillation-informed encoding) once, not on every query.
"""
from __future__ import annotations

import os

from models.graph import DocumentGraph
from utils.config import Settings, get_settings


def _path_for(document_id: str, settings: Settings) -> str:
    return os.path.join(settings.graph_store_dir, f"{document_id}.json")


def save_graph(graph: DocumentGraph, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    os.makedirs(settings.graph_store_dir, exist_ok=True)

    path = _path_for(graph.document_id, settings)
    with open(path, "w", encoding="utf-8") as f:
        f.write(graph.model_dump_json())
    return path


def load_graph(document_id: str, settings: Settings | None = None) -> DocumentGraph:
    settings = settings or get_settings()
    path = _path_for(document_id, settings)

    if not os.path.exists(path):
        raise FileNotFoundError(f"No stored graph for document_id={document_id!r} at {path}")

    with open(path, "r", encoding="utf-8") as f:
        return DocumentGraph.model_validate_json(f.read())


def graph_exists(document_id: str, settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    return os.path.exists(_path_for(document_id, settings))
