"""Entry point tying node_builder + edge_builder into one DocumentGraph."""
from __future__ import annotations

from models.document import Document
from models.graph import DocumentGraph
from services.graph_construction.edge_builder import build_edges
from services.graph_construction.node_builder import build_nodes


def build_document_graph(document: Document) -> DocumentGraph:
    nodes, element_to_node = build_nodes(document)
    edges = build_edges(document, nodes, element_to_node)
    return DocumentGraph(document_id=document.document_id, nodes=nodes, edges=edges)
