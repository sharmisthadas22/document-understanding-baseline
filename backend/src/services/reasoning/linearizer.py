"""
Linearizes a RetrievedSubgraph into structure-marked text the LLM reasoning
layer consumes (paper 3.3: "linearized with structure markers"), so the
LLM sees explicit page/section/table boundaries instead of a flat
concatenation of chunks - the whole point of retrieving a subgraph instead
of independent top-k chunks.
"""
from __future__ import annotations

from models.graph import EdgeType, NodeType
from services.retrieval.graph_retriever import RetrievedSubgraph

_TYPE_MARKERS = {
    NodeType.PAGE: ("[PAGE {text}]", "[/PAGE]"),
    NodeType.SECTION: ("[SECTION: {text}]", "[/SECTION]"),
    NodeType.TABLE: ("[TABLE]", "[/TABLE]"),
    NodeType.TABLE_CELL: ("[CELL]", "[/CELL]"),
    NodeType.FIGURE: ("[FIGURE]", "[/FIGURE]"),
    NodeType.CAPTION: ("[CAPTION]", "[/CAPTION]"),
    NodeType.BLOCK: ("", ""),
    NodeType.LINE: ("", ""),
    NodeType.WORD: ("", ""),
}


def linearize_subgraph(subgraph: RetrievedSubgraph) -> str:
    """Render nodes in page -> section -> block reading order, wrapping
    tables/figures/captions in explicit markers and noting cross-reference
    edges inline so the LLM can see "this table caption references this
    paragraph" as structure, not just adjacent text."""
    ordered_nodes = _order_for_reading(subgraph)

    lines: list[str] = []
    for node in ordered_nodes:
        open_marker, close_marker = _TYPE_MARKERS.get(node.node_type, ("", ""))
        open_marker = open_marker.format(text=node.text or "")
        if node.text:
            if open_marker:
                lines.append(open_marker)
            lines.append(node.text)
            if close_marker:
                lines.append(close_marker)

    cross_refs = [e for e in subgraph.edges if e.edge_type == EdgeType.CROSS_REFERENCE]
    if cross_refs:
        node_by_id = {n.node_id: n for n in subgraph.nodes}
        lines.append("\n[CROSS-REFERENCES]")
        for edge in cross_refs:
            source = node_by_id.get(edge.source_id)
            target = node_by_id.get(edge.target_id)
            if source and target:
                lines.append(f"- \"{_truncate(source.text)}\" references \"{_truncate(target.text)}\"")

    return "\n".join(lines)


def _order_for_reading(subgraph: RetrievedSubgraph) -> list:
    """Order by (page_number, y0, x0) when bbox is available, so linearized
    text roughly follows visual reading order even though the retrieved
    set is a subgraph, not a contiguous span."""

    def sort_key(node):
        if node.bbox is not None:
            return (node.bbox.page_number, node.bbox.y0, node.bbox.x0)
        return (0, 0, 0)

    return sorted(subgraph.nodes, key=sort_key)


def _truncate(text: str | None, max_len: int = 80) -> str:
    text = text or ""
    return text if len(text) <= max_len else text[: max_len - 1] + "…"
