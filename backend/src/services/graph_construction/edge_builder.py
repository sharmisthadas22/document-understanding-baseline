"""
Multi-relational edge construction (paper 3.1): spatial proximity,
reading-order, same-section, cross-reference, and table-cell-to-caption
edges. Consumes the (nodes, element_to_node) pair from node_builder plus
the original Document (for bboxes/reading order/section membership that
were only implicit in the node list).
"""
from __future__ import annotations

import uuid

from models.document import Document, DocumentElement, ElementType
from models.graph import EdgeType, GraphEdge, GraphNode, NodeType
from services.graph_construction.cross_reference import (
    find_cross_reference_mentions,
    index_caption,
    resolve_cross_references,
)

# Two elements are "spatially proximate" if the gap between their bounding
# boxes is under this fraction of the page height/width. Kept coarse
# because this edge type isn't the paper's novelty - it's the fallback
# structure attention distillation (services.distillation) is compared
# against in the "heuristic vs. distilled edges" ablation.
_PROXIMITY_THRESHOLD_FRACTION = 0.03


def build_edges(
    document: Document,
    nodes: list[GraphNode],
    element_to_node: dict[str, str],
) -> list[GraphEdge]:
    edges: list[GraphEdge] = []

    for page in document.pages:
        page_node_id = f"page-{document.document_id}-{page.page_number}"
        lines = sorted(
            (e for e in page.elements if e.element_type == ElementType.LINE),
            key=lambda e: e.reading_order_index,
        )
        blocks = [e for e in page.elements if e.element_type == ElementType.BLOCK]

        edges.extend(_build_reading_order_edges(lines))
        edges.extend(_build_spatial_proximity_edges(page.elements, page.width, page.height))
        edges.extend(_build_parent_of_edges(page.elements, page_node_id))
        edges.extend(_build_same_section_edges(blocks, element_to_node))

    edges.extend(_build_table_caption_edges(document, element_to_node))
    edges.extend(_build_cross_reference_edges(document, element_to_node))

    return edges


def _new_edge(edge_type: EdgeType, source_id: str, target_id: str, weight: float = 1.0) -> GraphEdge:
    return GraphEdge(
        edge_id=str(uuid.uuid4()),
        edge_type=edge_type,
        source_id=source_id,
        target_id=target_id,
        weight=weight,
        source_method="heuristic",
    )


def _build_reading_order_edges(ordered_elements: list[DocumentElement]) -> list[GraphEdge]:
    """Sequential edges between consecutive lines in reading order, so the
    GNN can propagate information along the natural reading path."""
    edges = []
    for prev_el, next_el in zip(ordered_elements, ordered_elements[1:]):
        edges.append(_new_edge(EdgeType.READING_ORDER, prev_el.element_id, next_el.element_id))
    return edges


def _build_spatial_proximity_edges(
    elements: list[DocumentElement], page_width: float, page_height: float
) -> list[GraphEdge]:
    """Connect line-level elements whose bounding boxes are close together,
    independent of reading order (catches multi-column layouts, sidebars,
    footnote-to-body proximity)."""
    lines = [e for e in elements if e.element_type == ElementType.LINE]
    threshold = _PROXIMITY_THRESHOLD_FRACTION * max(page_width, page_height)

    edges = []
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            if _vertical_gap(a, b) <= threshold and _horizontal_overlap(a, b):
                edges.append(_new_edge(EdgeType.SPATIAL_PROXIMITY, a.element_id, b.element_id))
    return edges


def _vertical_gap(a: DocumentElement, b: DocumentElement) -> float:
    if a.bbox.y1 <= b.bbox.y0:
        return b.bbox.y0 - a.bbox.y1
    if b.bbox.y1 <= a.bbox.y0:
        return a.bbox.y0 - b.bbox.y1
    return 0.0  # overlapping vertically


def _horizontal_overlap(a: DocumentElement, b: DocumentElement) -> bool:
    return a.bbox.x0 < b.bbox.x1 and b.bbox.x0 < a.bbox.x1


def _build_parent_of_edges(elements: list[DocumentElement], page_node_id: str) -> list[GraphEdge]:
    """Hierarchy edges page -> block -> line -> word, so the GNN has an
    explicit containment structure alongside the flat spatial/reading-order
    edges."""
    edges = []
    blocks = [e for e in elements if e.element_type == ElementType.BLOCK]
    lines = [e for e in elements if e.element_type == ElementType.LINE]
    words = [e for e in elements if e.element_type == ElementType.WORD]

    for block in blocks:
        edges.append(_new_edge(EdgeType.PARENT_OF, page_node_id, block.element_id))
        for line in lines:
            if _contains(block, line):
                edges.append(_new_edge(EdgeType.PARENT_OF, block.element_id, line.element_id))
                for word in words:
                    if _contains(line, word):
                        edges.append(_new_edge(EdgeType.PARENT_OF, line.element_id, word.element_id))

    return edges


def _contains(outer: DocumentElement, inner: DocumentElement) -> bool:
    return (
        outer.bbox.x0 - 1 <= inner.bbox.x0
        and outer.bbox.x1 + 1 >= inner.bbox.x1
        and outer.bbox.y0 - 1 <= inner.bbox.y0
        and outer.bbox.y1 + 1 >= inner.bbox.y1
    )


def _build_same_section_edges(
    blocks: list[DocumentElement], element_to_node: dict[str, str]
) -> list[GraphEdge]:
    """Connect every block to the section node it was assigned to by
    node_builder's heading-grouping pass."""
    edges = []
    for block in blocks:
        section_node_id = element_to_node.get(block.element_id)
        if section_node_id and section_node_id.startswith("section-"):
            edges.append(_new_edge(EdgeType.SAME_SECTION, block.element_id, section_node_id))
    return edges


def _build_table_caption_edges(
    document: Document, element_to_node: dict[str, str]
) -> list[GraphEdge]:
    """Link table-cell nodes to their caption node, so a retrieved table
    always comes with the caption that explains it (paper 3.1: "a
    retrieved table comes with its caption... not stripped of them")."""
    edges = []
    for page in document.pages:
        captions = [e for e in page.elements if e.element_type == ElementType.CAPTION]
        cells = [e for e in page.elements if e.element_type == ElementType.TABLE_CELL]

        for caption in captions:
            # Nearest table (by vertical distance) is assumed to belong to this caption.
            nearby_cells = sorted(cells, key=lambda c: _vertical_gap(caption, c))[:1]
            for cell in nearby_cells:
                edges.append(
                    _new_edge(EdgeType.TABLE_CELL_TO_CAPTION, cell.element_id, caption.element_id)
                )
                edges.append(_new_edge(EdgeType.CAPTION_OF, caption.element_id, cell.element_id))

    return edges


def _build_cross_reference_edges(
    document: Document, element_to_node: dict[str, str]
) -> list[GraphEdge]:
    """The paper's core novel edge type: "see Table 4", "as defined in
    Section 2.1", resolved to the actual caption/section node."""
    caption_index: dict[tuple[str, str], str] = {}
    for page in document.pages:
        for caption in (e for e in page.elements if e.element_type == ElementType.CAPTION):
            key = index_caption(caption.element_id, caption.text or "")
            if key:
                caption_index[key] = caption.element_id

    edges = []
    for page in document.pages:
        for element in page.elements:
            if element.element_type not in (ElementType.LINE, ElementType.BLOCK):
                continue
            mentions = find_cross_reference_mentions(element.element_id, element.text or "")
            for source_id, target_id in resolve_cross_references(mentions, caption_index):
                edges.append(_new_edge(EdgeType.CROSS_REFERENCE, source_id, target_id))

    return edges
