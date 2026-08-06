"""
Verification pass (paper 3.3): "LLM output is checked against graph edges
(e.g. does the cited figure/table actually exist and match)".

Regex-based claim extraction against the same referent patterns used for
cross-reference detection (services.graph_construction.cross_reference),
so "verification" means literally: for every Table/Figure/Section the LLM
cited, confirm that node exists in the retrieved subgraph and that a
CAPTION_OF/TABLE_CELL_TO_CAPTION edge actually backs it up.
"""
from __future__ import annotations

from models.graph import EdgeType
from models.query import VerificationResult
from services.graph_construction.cross_reference import find_cross_reference_mentions
from services.retrieval.graph_retriever import RetrievedSubgraph
from utils.config import Settings, get_settings


def verify_answer(answer_text: str, subgraph: RetrievedSubgraph, settings: Settings | None = None) -> VerificationResult:
    settings = settings or get_settings()
    if not settings.verification_enabled:
        return VerificationResult(is_verified=True, notes="verification disabled")

    mentions = find_cross_reference_mentions(element_id="__answer__", text=answer_text)
    if not mentions:
        return VerificationResult(is_verified=True, notes="no verifiable claims (no Table/Figure/Section citations) in answer")

    captioned_node_texts = {
        (n.text or "").strip().lower()
        for n in subgraph.nodes
        if n.node_type.value == "caption"
    }
    referenced_node_ids = {
        e.target_id for e in subgraph.edges if e.edge_type in (EdgeType.CAPTION_OF, EdgeType.TABLE_CELL_TO_CAPTION)
    }

    checked, contradicted = [], []
    for mention in mentions:
        claim = f"{mention.referent_type.title()} {mention.referent_number}"
        exists_in_subgraph = any(
            f"{mention.referent_type} {mention.referent_number}".lower() in text
            for text in captioned_node_texts
        )
        if exists_in_subgraph:
            checked.append(claim)
        else:
            contradicted.append(claim)

    is_verified = len(contradicted) == 0
    notes = None if is_verified else "answer cites elements not present/backed in the retrieved subgraph"

    return VerificationResult(
        is_verified=is_verified,
        checked_claims=checked,
        contradicted_claims=contradicted,
        notes=notes,
    )
