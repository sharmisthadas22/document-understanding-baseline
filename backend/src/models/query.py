"""Request/response schemas for the retrieval + LLM reasoning API (paper 3.3)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    document_id: str
    question: str
    top_k_nodes: Optional[int] = None  # overrides Settings.retrieval_top_k_nodes


class Citation(BaseModel):
    """A graph node the answer relied on, so answers stay traceable back
    to the exact table/paragraph/figure that produced them."""

    node_id: str
    node_type: str
    text_snippet: Optional[str] = None
    page_number: Optional[int] = None


class VerificationResult(BaseModel):
    """Output of services.reasoning.verifier: does the LLM's answer hold up
    against the retrieved subgraph's actual edges (paper 3.3, e.g. "does the
    cited figure/table actually exist and match")."""

    is_verified: bool
    checked_claims: list[str] = Field(default_factory=list)
    contradicted_claims: list[str] = Field(default_factory=list)
    notes: Optional[str] = None


class QueryResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    verification: Optional[VerificationResult] = None
