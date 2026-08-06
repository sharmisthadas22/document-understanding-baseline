"""
Document processing endpoints: PDF -> parsed Document -> DocumentGraph
(paper 3.1 pipeline, minus GNN encoding/distillation, which needs the
teacher model and is triggered separately once you're running real
experiments rather than on every upload).
"""
from __future__ import annotations

import os
import uuid

from fastapi import APIRouter, HTTPException

from services.graph_construction.build import build_document_graph
from services.parsing.pdf_parser import parse_pdf
from services.storage.graph_store import graph_exists, load_graph, save_graph
from utils.config import get_settings

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/{filename}/graph")
def build_graph_for_uploaded_file(filename: str):
    """Parse an already-uploaded PDF (by filename, from Settings.upload_dir)
    and build its heterogeneous document graph, persisting it to
    Settings.graph_store_dir so later /query calls don't reparse."""
    settings = get_settings()
    source_path = os.path.join(settings.upload_dir, filename)

    if not os.path.exists(source_path):
        raise HTTPException(status_code=404, detail=f"No uploaded file named {filename!r}. Upload it via POST /upload first.")

    document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, source_path))

    try:
        document = parse_pdf(source_path, document_id=document_id)
        graph = build_document_graph(document)
        save_graph(graph)
    except RuntimeError as e:
        # Raised by pdf_parser/ocr when an optional dependency (PyMuPDF,
        # pytesseract) isn't installed yet.
        raise HTTPException(status_code=503, detail=str(e))

    return {
        "document_id": document_id,
        "page_count": document.page_count,
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
    }


@router.get("/{document_id}/graph")
def get_document_graph(document_id: str):
    if not graph_exists(document_id):
        raise HTTPException(status_code=404, detail="No graph stored for this document_id yet. POST /documents/{filename}/graph first.")
    return load_graph(document_id)
