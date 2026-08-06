"""
App entry point. Wires together the document-understanding pipeline
described in paper_2026.docx:

  POST /upload            -> save a PDF                       (api/upload.py)
  POST /documents/{f}/graph -> parse + build heterogeneous graph (api/documents.py)
  GET  /documents/{id}/graph -> fetch a stored graph            (api/documents.py)
  POST /query              -> graph retrieval + LLM reasoning   (api/query.py)

GNN encoding and attention distillation (services/gnn, services/distillation)
are not exposed as endpoints yet - they're training-time components, driven
by scripts once real datasets/teacher compute are wired up, not per-request
API calls.
"""
from fastapi import FastAPI

from api.documents import router as documents_router
from api.query import router as query_router
from api.upload import router as upload_router

app = FastAPI(title="Document Understanding Baseline")

app.include_router(upload_router)
app.include_router(documents_router)
app.include_router(query_router)


@app.get("/")
def read_root():
    return {"message": "Backend is running!"}
