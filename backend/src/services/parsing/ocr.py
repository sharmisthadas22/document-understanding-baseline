"""
OCR fallback for scanned pages (no extractable PDF text layer).

Kept as a separate stage from pdf_parser so the common case (native text
PDFs) never pays the OCR cost, and so the OCR backend can be swapped
(pytesseract now, a hosted OCR API later) without touching parsing logic.
"""
from __future__ import annotations

import uuid

from models.document import BoundingBox, DocumentElement, ElementType, Page

try:
    import pytesseract
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency, see requirements.txt
    pytesseract = None
    Image = None


def _require_ocr_deps() -> None:
    if pytesseract is None:
        raise RuntimeError(
            "pytesseract/Pillow are not installed, or the Tesseract binary "
            "is not on PATH. Run `pip install pytesseract pillow` and "
            "install Tesseract OCR (see backend/requirements.txt)."
        )


def ocr_page(page_image: "Image.Image", page_number: int) -> list[DocumentElement]:
    """Run OCR on a rendered page image, returning word-level elements with
    bounding boxes and per-word confidence, in the same shape pdf_parser
    produces for native-text pages so downstream node/edge builders don't
    need to special-case OCR'd content."""
    _require_ocr_deps()

    ocr_data = pytesseract.image_to_data(page_image, output_type=pytesseract.Output.DICT)
    elements: list[DocumentElement] = []

    for i, text in enumerate(ocr_data["text"]):
        text = text.strip()
        if not text:
            continue

        x, y, w, h = (
            ocr_data["left"][i],
            ocr_data["top"][i],
            ocr_data["width"][i],
            ocr_data["height"][i],
        )
        confidence = float(ocr_data["conf"][i])

        elements.append(
            DocumentElement(
                element_id=str(uuid.uuid4()),
                element_type=ElementType.WORD,
                text=text,
                bbox=BoundingBox(x0=x, y0=y, x1=x + w, y1=y + h, page_number=page_number),
                reading_order_index=i,
                ocr_confidence=confidence / 100.0 if confidence >= 0 else None,
            )
        )

    return elements


def ocr_document_page(document_source_path: str, page: Page, dpi: int = 300) -> Page:
    """Render one PDF page to an image and OCR it, returning an updated Page
    with word-level elements populated. Rendering uses PyMuPDF (already a
    dependency via pdf_parser) rather than a separate pdf2image dependency."""
    _require_ocr_deps()

    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyMuPDF (fitz) is required to render pages for OCR.") from exc

    with fitz.open(document_source_path) as pdf:
        pdf_page = pdf[page.page_number - 1]
        pix = pdf_page.get_pixmap(dpi=dpi)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    elements = ocr_page(image, page.page_number)
    return page.model_copy(update={"elements": elements, "is_scanned": True})
