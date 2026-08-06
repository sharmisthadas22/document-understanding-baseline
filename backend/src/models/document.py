"""
Data model for a parsed document, prior to graph construction.

Populated by services.parsing.pdf_parser (+ services.parsing.ocr for
scanned pages). This is the intermediate representation that
services.graph_construction consumes to build multi-scale nodes.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Pixel/point coordinates of an element on a page, top-left origin."""

    x0: float
    y0: float
    x1: float
    y1: float
    page_number: int


class ElementType(str, Enum):
    """Coarse visual role of a text/graphic element, used for both node
    typing (heterogeneous GNN) and cross-page identity resolution."""

    WORD = "word"
    LINE = "line"
    BLOCK = "block"
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    TABLE = "table"
    TABLE_CELL = "table_cell"
    FIGURE = "figure"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    SECTION = "section"
    PAGE = "page"


class DocumentElement(BaseModel):
    """A single extracted element (word, line, block, table, figure, ...).

    This is the raw unit multi-scale node construction
    (services.graph_construction.node_builder) groups into the
    word/line/block/section/page node hierarchy.
    """

    element_id: str
    element_type: ElementType
    text: Optional[str] = None
    bbox: BoundingBox
    reading_order_index: int = Field(
        description="Index of this element within the page's reading order, "
        "used to build reading-order edges."
    )
    section_path: list[str] = Field(
        default_factory=list,
        description="Heading hierarchy this element falls under, "
        "e.g. ['3. Method', '3.2 Attention Distillation'].",
    )
    # Populated for scanned pages where text came from OCR rather than the
    # PDF text layer; downstream consumers can weight confidence accordingly.
    ocr_confidence: Optional[float] = None


class Page(BaseModel):
    page_number: int
    width: float
    height: float
    elements: list[DocumentElement] = Field(default_factory=list)
    is_scanned: bool = False  # True if this page required OCR


class Document(BaseModel):
    """A fully parsed, multi-page document ready for graph construction."""

    document_id: str
    filename: str
    source_path: str
    page_count: int
    pages: list[Page] = Field(default_factory=list)
