"""
The heterogeneous document graph: nodes at multiple scales, multi-relational
edges, and the container type produced by services.graph_construction and
consumed by services.gnn / services.retrieval.

Mirrors paper section 3.1 (node/edge construction, visual scene-graph
formalism, cross-page identity resolution).
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from models.document import BoundingBox, ElementType


class NodeType(str, Enum):
    """Heterogeneous node types, one per node scale (paper 3.1)."""

    WORD = "word"
    LINE = "line"
    BLOCK = "block"
    SECTION = "section"
    PAGE = "page"
    TABLE = "table"
    TABLE_CELL = "table_cell"
    FIGURE = "figure"
    CAPTION = "caption"


class EdgeType(str, Enum):
    """Multi-relational edge types (paper 3.1).

    CROSS_REFERENCE is the paper's core novelty relative to prior work,
    which only has SPATIAL_PROXIMITY / READING_ORDER / hierarchy edges.
    """

    SPATIAL_PROXIMITY = "spatial_proximity"
    READING_ORDER = "reading_order"
    SAME_SECTION = "same_section"
    CROSS_REFERENCE = "cross_reference"       # e.g. "see Table 4"
    TABLE_CELL_TO_CAPTION = "table_cell_to_caption"
    CONTINUES_ON = "continues_on"             # cross-page continuation (paper's node #2 direction)
    CAPTION_OF = "caption_of"
    DEFINES = "defines"
    PARENT_OF = "parent_of"                   # hierarchy: page -> section -> block -> line -> word


class GraphNode(BaseModel):
    node_id: str
    node_type: NodeType
    text: Optional[str] = None
    bbox: Optional[BoundingBox] = None
    # Set for nodes that are the same visual entity re-identified across
    # pages (e.g. a table fragment continued from page 12 to 13) — see
    # paper's cross-page node identity resolution direction.
    canonical_entity_id: Optional[str] = None
    # Filled in once the GNN encoder has run; kept optional so the model
    # doubles as the pre-encoding representation too.
    embedding: Optional[list[float]] = None

    @classmethod
    def from_element_type(cls, element_type: ElementType) -> NodeType:
        """Map a raw parsed ElementType onto a graph NodeType, since not
        every ElementType becomes its own node scale (e.g. PARAGRAPH/
        HEADING/FOOTNOTE fold into BLOCK)."""
        mapping = {
            ElementType.WORD: NodeType.WORD,
            ElementType.LINE: NodeType.LINE,
            ElementType.BLOCK: NodeType.BLOCK,
            ElementType.PARAGRAPH: NodeType.BLOCK,
            ElementType.HEADING: NodeType.BLOCK,
            ElementType.FOOTNOTE: NodeType.BLOCK,
            ElementType.SECTION: NodeType.SECTION,
            ElementType.PAGE: NodeType.PAGE,
            ElementType.TABLE: NodeType.TABLE,
            ElementType.TABLE_CELL: NodeType.TABLE_CELL,
            ElementType.FIGURE: NodeType.FIGURE,
            ElementType.CAPTION: NodeType.CAPTION,
        }
        return mapping[element_type]


class GraphEdge(BaseModel):
    edge_id: str
    edge_type: EdgeType
    source_id: str
    target_id: str
    # 1.0 for heuristic edges (spatial/reading-order/cross-ref regex hits);
    # a learned score in [0, 1] for edges induced by attention distillation
    # (services.distillation.attention_to_graph) — lets ablations compare
    # heuristic vs. distilled topologies on equal footing.
    weight: float = 1.0
    # Provenance so ablations can isolate "heuristic edges vs. distilled
    # edges" (paper's experiments section).
    source_method: str = "heuristic"  # "heuristic" | "distilled" | "annotated"


class DocumentGraph(BaseModel):
    """The full heterogeneous, multi-page document graph for one document."""

    document_id: str
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)

    def nodes_by_type(self, node_type: NodeType) -> list[GraphNode]:
        return [n for n in self.nodes if n.node_type == node_type]

    def edges_from(self, node_id: str) -> list[GraphEdge]:
        return [e for e in self.edges if e.source_id == node_id]

    def edges_of_type(self, edge_type: EdgeType) -> list[GraphEdge]:
        return [e for e in self.edges if e.edge_type == edge_type]
