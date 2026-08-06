"""
POST /query - retrieval + LLM reasoning + verification over an already
graph-built document (paper 3.3).
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from models.query import QueryRequest, QueryResponse
from services.reasoning.llm_reasoner import LLMReasoner
from services.reasoning.verifier import verify_answer
from services.retrieval.graph_retriever import GraphRetriever
from services.storage.graph_store import graph_exists, load_graph
from utils.config import get_settings

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
def query_document(request: QueryRequest):
    if not graph_exists(request.document_id):
        raise HTTPException(
            status_code=404,
            detail="No graph stored for this document_id. POST /documents/{filename}/graph first.",
        )

    settings = get_settings()
    graph = load_graph(request.document_id)

    retriever = GraphRetriever(settings=settings)
    reasoner = LLMReasoner(retriever=retriever, settings=settings)

    try:
        response = reasoner.answer(graph, request.question, top_k=request.top_k_nodes)
    except RuntimeError as e:
        # Raised when an optional dependency (torch, langchain-anthropic) isn't installed yet.
        raise HTTPException(status_code=503, detail=str(e))

    if settings.verification_enabled:
        subgraph = retriever.retrieve(graph, request.question, top_k=request.top_k_nodes)
        response.verification = verify_answer(response.answer, subgraph, settings)

    return response
