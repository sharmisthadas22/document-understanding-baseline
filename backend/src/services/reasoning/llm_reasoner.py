"""
LLM reasoning layer (paper 3.3): consumes the retrieved, linearized
subgraph to answer questions or extract fields.

Uses langchain (already in requirements.txt) as the LLM call abstraction
so the actual model backing `reasoning_llm_model` (Settings, utils/config.py)
can be swapped without touching this module.
"""
from __future__ import annotations

from models.graph import DocumentGraph, NodeType
from models.query import Citation, QueryResponse
from services.reasoning.linearizer import linearize_subgraph
from services.retrieval.graph_retriever import GraphRetriever, RetrievedSubgraph
from utils.config import Settings, get_settings

try:
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError:  # pragma: no cover - optional dependency, see requirements.txt
    HumanMessage = None
    SystemMessage = None

_SYSTEM_PROMPT = """You are a document question-answering assistant. You are given a \
structured excerpt of a document, with explicit [PAGE], [SECTION], [TABLE], \
[FIGURE], and [CAPTION] markers, plus a [CROSS-REFERENCES] section listing \
which passages reference which. Answer the user's question using only this \
excerpt. Cite the specific page/section/table you drew the answer from."""


def _build_llm(settings: Settings):
    """Resolves Settings.reasoning_llm_model to a langchain chat model.
    Left as a thin factory so swapping providers (Anthropic, OpenAI, a
    local model) is a config change, not a code change."""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=settings.reasoning_llm_model)


class LLMReasoner:
    def __init__(self, retriever: GraphRetriever | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.retriever = retriever or GraphRetriever(settings=self.settings)
        self._llm = None

    def answer(self, graph: DocumentGraph, question: str, top_k: int | None = None) -> QueryResponse:
        subgraph = self.retriever.retrieve(graph, question, top_k=top_k)
        linearized_context = linearize_subgraph(subgraph)

        answer_text = self._call_llm(linearized_context, question)
        citations = self._build_citations(subgraph)

        return QueryResponse(
            document_id=graph.document_id,
            question=question,
            answer=answer_text,
            citations=citations,
        )

    def _call_llm(self, context: str, question: str) -> str:
        if self._llm is None:
            self._llm = _build_llm(self.settings)

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"DOCUMENT EXCERPT:\n{context}\n\nQUESTION: {question}"),
        ]
        response = self._llm.invoke(messages)
        return response.content

    def _build_citations(self, subgraph: RetrievedSubgraph) -> list[Citation]:
        node_by_id = {n.node_id: n for n in subgraph.nodes}
        citations = []
        for node_id in subgraph.seed_node_ids:
            node = node_by_id.get(node_id)
            if node is None:
                continue
            citations.append(
                Citation(
                    node_id=node.node_id,
                    node_type=node.node_type.value,
                    text_snippet=(node.text or "")[:200],
                    page_number=node.bbox.page_number if node.bbox else None,
                )
            )
        return citations
