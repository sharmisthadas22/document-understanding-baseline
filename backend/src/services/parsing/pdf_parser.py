"""
PDF -> Document parsing (paper 3.1: "built from PDF metadata + OCR, not
from images alone - cheaper, more precise than pure vision").

Uses PyMuPDF (fitz) rather than pypdf because we need per-word/line/block
bounding boxes to build the multi-scale node hierarchy and spatial edges;
pypdf only gives us a flat text stream.

Pages with no extractable text layer (scanned documents) are flagged and
handed off to services.parsing.ocr.
"""
from __future__ import annotations

import uuid

from models.document import BoundingBox, Document, DocumentElement, ElementType, Page

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - optional dependency, see requirements.txt
    fitz = None

# Pages with fewer extractable characters than this are treated as scanned
# and routed to OCR instead of the native text layer.
_SCANNED_PAGE_CHAR_THRESHOLD = 20


def _require_fitz() -> None:
    if fitz is None:
        raise RuntimeError(
            "PyMuPDF (fitz) is not installed. Run `pip install pymupdf` "
            "(see backend/requirements.txt) to enable PDF parsing."
        )


def parse_pdf(source_path: str, document_id: str | None = None) -> Document:
    """Parse a PDF file into a Document of pages -> word/line/block elements.

    Word/line/block elements come straight from PyMuPDF's layout analysis.
    Section and page-level nodes are derived later, in
    services.graph_construction.node_builder, from these finer-grained
    elements (heading detection groups blocks into sections).
    """
    _require_fitz()

    document_id = document_id or str(uuid.uuid4())
    pages: list[Page] = []

    with fitz.open(source_path) as pdf:
        for page_index, pdf_page in enumerate(pdf, start=1):
            page_text = pdf_page.get_text("text")
            is_scanned = len(page_text.strip()) < _SCANNED_PAGE_CHAR_THRESHOLD

            elements: list[DocumentElement] = []
            reading_order_index = 0

            if not is_scanned:
                raw = pdf_page.get_text("dict")
                for block in raw.get("blocks", []):
                    if block.get("type") != 0:  # 0 = text block, 1 = image block
                        continue

                    block_bbox = block["bbox"]
                    block_text_parts: list[str] = []

                    for line in block.get("lines", []):
                        line_bbox = line["bbox"]
                        line_text_parts: list[str] = []

                        for span in line.get("spans", []):
                            for word_text, word_bbox in _split_span_into_words(span):
                                elements.append(
                                    DocumentElement(
                                        element_id=str(uuid.uuid4()),
                                        element_type=ElementType.WORD,
                                        text=word_text,
                                        bbox=BoundingBox(
                                            x0=word_bbox[0], y0=word_bbox[1],
                                            x1=word_bbox[2], y1=word_bbox[3],
                                            page_number=page_index,
                                        ),
                                        reading_order_index=reading_order_index,
                                    )
                                )
                                reading_order_index += 1
                                line_text_parts.append(word_text)

                        line_text = " ".join(line_text_parts)
                        if line_text:
                            elements.append(
                                DocumentElement(
                                    element_id=str(uuid.uuid4()),
                                    element_type=ElementType.LINE,
                                    text=line_text,
                                    bbox=BoundingBox(
                                        x0=line_bbox[0], y0=line_bbox[1],
                                        x1=line_bbox[2], y1=line_bbox[3],
                                        page_number=page_index,
                                    ),
                                    reading_order_index=reading_order_index,
                                )
                            )
                            block_text_parts.append(line_text)

                    block_text = "\n".join(block_text_parts)
                    if block_text:
                        elements.append(
                            DocumentElement(
                                element_id=str(uuid.uuid4()),
                                element_type=ElementType.BLOCK,
                                text=block_text,
                                bbox=BoundingBox(
                                    x0=block_bbox[0], y0=block_bbox[1],
                                    x1=block_bbox[2], y1=block_bbox[3],
                                    page_number=page_index,
                                ),
                                reading_order_index=reading_order_index,
                            )
                        )

            pages.append(
                Page(
                    page_number=page_index,
                    width=pdf_page.rect.width,
                    height=pdf_page.rect.height,
                    elements=elements,
                    is_scanned=is_scanned,
                )
            )

    return Document(
        document_id=document_id,
        filename=source_path.split("/")[-1].split("\\")[-1],
        source_path=source_path,
        page_count=len(pages),
        pages=pages,
    )


def _split_span_into_words(span: dict) -> list[tuple[str, tuple[float, float, float, float]]]:
    """PyMuPDF gives us spans (runs of same-styled text), not individual
    word bboxes. We approximate per-word bboxes by splitting on whitespace
    and dividing the span's bbox proportionally to character count -
    good enough for spatial-proximity edges; not pixel-perfect."""
    text = span["text"]
    words = text.split()
    if not words:
        return []

    x0, y0, x1, y1 = span["bbox"]
    total_chars = len(text) or 1
    span_width = x1 - x0

    results = []
    cursor = 0.0
    for word in words:
        word_char_len = len(word) + 1  # +1 approximates the trailing space
        word_width = span_width * (word_char_len / total_chars)
        word_x0 = x0 + cursor
        word_x1 = word_x0 + word_width
        results.append((word, (word_x0, y0, word_x1, y1)))
        cursor += word_width

    return results


def needs_ocr(document: Document) -> list[Page]:
    """Pages parse_pdf flagged as scanned - hand these to services.parsing.ocr."""
    return [page for page in document.pages if page.is_scanned]
