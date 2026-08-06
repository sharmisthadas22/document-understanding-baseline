"""POST /upload - accepts a PDF and saves it to Settings.upload_dir.

Moved here (from main.py) so main.py only wires routers together; the
upload behavior itself is unchanged from the original single-file version.
"""
from __future__ import annotations

import os

from fastapi import APIRouter, File, HTTPException, UploadFile

from utils.config import get_settings

router = APIRouter(tags=["upload"])


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Accept a single PDF upload and save it to the uploads folder."""
    settings = get_settings()

    is_pdf_content_type = file.content_type == "application/pdf"
    is_pdf_extension = file.filename.lower().endswith(".pdf")
    if not (is_pdf_content_type and is_pdf_extension):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    os.makedirs(settings.upload_dir, exist_ok=True)
    save_path = os.path.join(settings.upload_dir, file.filename)

    try:
        contents = await file.read()
        with open(save_path, "wb") as f:
            f.write(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")
    finally:
        await file.close()

    return {
        "message": "File uploaded successfully.",
        "filename": file.filename,
    }
