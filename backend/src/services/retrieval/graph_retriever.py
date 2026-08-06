"""
Learned graph-to-token retrieval (paper 3.1/3.3): instead of naive top-k
chunk retrieval, use GNN node embeddings + a lightweight scoring head to
retrieve the subgraph relevant to a query, preserving structural context
(a retrieved table comes with its caption and referencing paragraph, not
stripped of them).

Two-stage:
  1. Score every node against the query embedding (cosine sim, or the
     learned scoring head once trained).
  2. Expand from the top-scoring "seed" nodes along graph edges (1-hop by
     default) so the retrieved set stays a connected subgraph rather than
     a bag of disconnected nodes - this is what naive top-k chunk RAG
     can't do, and what the paper's ablation ("flat-chunk RAG baselines
     fail on cross-page questions") targets directly.
"""
from __future__ import annotations

from dataclasses import dataclass

from models.graph import DocumentGraph, GraphEdge, GraphNode
from utils.config import Settings, get_settings

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("torch is required for graph retrieval scoring (see backend/requirements.txt).")


@dataclass
class RetrievedSubgraph:
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    seed_node_ids: list[str]  # the top-scoring nodes before edge expansion, for debugging/eval


class ScoringHead(nn.Module if nn else object):
    """Lightweight learned relevance scorer: query embedding x node
    embedding -> relevance score. Starts as a plain dot-product (works
    zero-shot with any embedding model) and can be trained (paper 3.1:
    "GNN node embeddings + a lightweight scoring head") once you have
    query/relevant-node supervision from the downstream QA datasets
    (see datasets/qa_dataset.py)."""

    def __init__(self, embedding_dim: int):
        _require_torch()
        super().__init__()
        self.query_projection = nn.Linear(embedding_dim, embedding_dim)
        self.node_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, query_embedding: "torch.Tensor", node_embeddings: "torch.Tensor") -> "torch.Tensor":
        q = self.query_projection(query_embedding)
        n = self.node_projection(node_embeddings)
        return (n @ q) / (n.norm(dim=-1) * q.norm() + 1e-8)


class GraphRetriever:
    def __init__(self, scoring_head: ScoringHead | None = None, settings: Settings | None = None):
        self.scoring_head = scoring_head
        self.settings = settings or get_settings()

    def embed_query(self, query: str, model_name: str = "all-MiniLM-L6-v2") -> "torch.Tensor":
        _require_torch()
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        return model.encode(query, convert_to_tensor=True).float()

    def score_nodes(self, query_embedding: "torch.Tensor", nodes: list[GraphNode]) -> list[tuple[GraphNode, float]]:
        _require_torch()
        embedded_nodes = [n for n in nodes if n.embedding is not None]
        if not embedded_nodes:
            return []

        node_embeddings = torch.tensor([n.embedding for n in embedded_nodes])

        if self.scoring_head is not None:
            scores = self.scoring_head(query_embedding, node_embeddings)
        else:
            # Zero-shot fallback: plain cosine similarity, used before the
            # scoring head has been trained.
            scores = torch.nn.functional.cosine_similarity(
                node_embeddings, query_embedding.unsqueeze(0), dim=-1
            )

        return sorted(zip(embedded_nodes, scores.tolist()), key=lambda pair: pair[1], reverse=True)

    def retrieve(self, graph: DocumentGraph, query: str, top_k: int | None = None) -> RetrievedSubgraph:
        top_k = top_k or self.settings.retrieval_top_k_nodes

        query_embedding = self.embed_query(query)
        scored = self.score_nodes(query_embedding, graph.nodes)
        seed_nodes = [node for node, _ in scored[:top_k]]
        seed_ids = {n.node_id for n in seed_nodes}

        # 1-hop structural expansion: preserves context (table + caption +
        # referencing paragraph travel together) instead of returning
        # isolated top-k chunks.
        expanded_ids = set(seed_ids)
        expansion_edges: list[GraphEdge] = []
        for edge in graph.edges:
            if edge.source_id in seed_ids or edge.target_id in seed_ids:
                expansion_edges.append(edge)
                expanded_ids.add(edge.source_id)
                expanded_ids.add(edge.target_id)

        node_by_id = {n.node_id: n for n in graph.nodes}
        expanded_nodes = [node_by_id[nid] for nid in expanded_ids if nid in node_by_id]

        return RetrievedSubgraph(
            nodes=expanded_nodes,
            edges=expansion_edges,
            seed_node_ids=[n.node_id for n in seed_nodes],
        )
