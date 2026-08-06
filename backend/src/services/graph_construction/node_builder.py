"""
Multi-scale node construction (paper 3.1): nodes at word, line, block,
section, and page level, built from the parsed Document.

Word/line/block nodes map 1:1 onto DocumentElements from pdf_parser/ocr.
Section and page nodes are synthesized here: sections from heading
detection + indentation/font-size heuristics grouping consecutive blocks,
pages as one node per Page.
"""
from __future__ import annotations

import re
import uuid

from models.document import Document, DocumentElement, ElementType, Page
from models.graph import GraphNode, NodeType

# Headings are detected heuristically: short lines, often numbered
# ("3.2 Attention Distillation"), not ending in sentence punctuation.
_HEADING_PATTERN = re.compile(r"^(\d+(\.\d+)*\.?)\s+\S")
_MAX_HEADING_WORDS = 12


def build_nodes(document: Document) -> tuple[list[GraphNode], dict[str, str]]:
    """Build the full multi-scale node set for a document.

    Returns (nodes, element_id_to_node_id) - the mapping lets edge_builder
    translate DocumentElement adjacency (reading order, section grouping)
    into GraphEdge source/target node ids without recomputing it.
    """
    nodes: list[GraphNode] = []
    element_to_node: dict[str, str] = {}

    for page in document.pages:
        page_node_id = f"page-{document.document_id}-{page.page_number}"
        nodes.append(
            GraphNode(
                node_id=page_node_id,
                node_type=NodeType.PAGE,
                text=f"Page {page.page_number}",
            )
        )

        for element in page.elements:
            node_type = _element_type_to_node_type(element.element_type)
            if node_type is None:
                continue  # element scales we don't materialize as their own node (e.g. footnote -> block already covers it)

            node = GraphNode(
                node_id=element.element_id,
                node_type=node_type,
                text=element.text,
                bbox=element.bbox,
            )
            nodes.append(node)
            element_to_node[element.element_id] = node.node_id

        section_nodes, section_membership = _build_section_nodes(document.document_id, page)
        nodes.extend(section_nodes)
        element_to_node.update(section_membership)

    return nodes, element_to_node


def _element_type_to_node_type(element_type: ElementType) -> NodeType | None:
    try:
        return GraphNode.from_element_type(element_type)
    except KeyError:
        return None


def _build_section_nodes(document_id: str, page: Page) -> tuple[list[GraphNode], dict[str, str]]:
    """Group consecutive blocks under detected headings into SECTION nodes.

    This is a heuristic pass (paper doesn't specify exact heading detection,
    only that section-level nodes exist); it can be swapped for a learned
    heading classifier later without changing the node/edge schema.
    """
    blocks = [e for e in page.elements if e.element_type == ElementType.BLOCK]
    blocks.sort(key=lambda e: e.reading_order_index)

    sections: list[GraphNode] = []
    membership: dict[str, str] = {}

    current_section_id: str | None = None
    for block in blocks:
        first_line = (block.text or "").strip().split("\n")[0]
        if _looks_like_heading(first_line):
            current_section_id = f"section-{document_id}-{block.element_id}"
            sections.append(
                GraphNode(node_id=current_section_id, node_type=NodeType.SECTION, text=first_line)
            )

        if current_section_id:
            membership[block.element_id] = current_section_id

    return sections, membership


def _looks_like_heading(line: str) -> bool:
    if not line or len(line.split()) > _MAX_HEADING_WORDS:
        return False
    if _HEADING_PATTERN.match(line):
        return True
    return line.isupper() and 1 <= len(line.split()) <= _MAX_HEADING_WORDS
