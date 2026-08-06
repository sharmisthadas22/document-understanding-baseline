"""
Central configuration for the document-understanding pipeline.

Every stage of the pipeline (parsing, graph construction, GNN encoding,
attention distillation, retrieval, LLM reasoning) reads its settings from
here instead of hardcoding paths / model names, so the whole system can be
retargeted (e.g. swap teacher VLM, change storage paths) from one place.
"""
import os
from enum import Enum
from functools import lru_cache

from pydantic_settings import BaseSettings

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
# backend/src/utils/config.py -> backend/src/utils -> backend/src -> backend
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_db")
GRAPH_STORE_DIR = os.path.join(BASE_DIR, "graph_store")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")


class TeacherModel(str, Enum):
    """Candidate teacher VLMs for attention distillation (paper section 3.2).

    Docopilot is the primary teacher: it's natively trained (no RAG) on
    cross-page document dependencies via Doc-750K, and ships open weights,
    so its attention maps are accessible for distillation. InternVL3 and
    Qwen2.5-VL are cross-teacher ablations used to show the induced graph
    isn't a Docopilot-specific artifact.
    """

    DOCOPILOT = "docopilot"
    INTERNVL3_38B = "internvl3-38b"
    INTERNVL3_78B = "internvl3-78b"
    QWEN25_VL_32B = "qwen2.5-vl-32b"
    QWEN25_VL_72B = "qwen2.5-vl-72b"
    GLM_4_6V = "glm-4.6v"


class Settings(BaseSettings):
    """App-wide settings, overridable via environment variables or a .env file."""

    # --- storage ---
    upload_dir: str = UPLOAD_DIR
    vector_db_dir: str = VECTOR_DB_DIR
    graph_store_dir: str = GRAPH_STORE_DIR
    checkpoint_dir: str = CHECKPOINT_DIR

    # --- parsing ---
    ocr_enabled: bool = True
    ocr_dpi: int = 300

    # --- graph construction (paper section 3.1) ---
    # Node scales built for every document, from finest to coarsest grain.
    node_scales: list = ["word", "line", "block", "section", "page"]
    # Regex/NER-detected cross-reference phrases, e.g. "see Table 4",
    # "as defined in Section 2.1". This edge type is the paper's core
    # novelty relative to prior proximity/hierarchy-only document graphs.
    cross_reference_enabled: bool = True

    # --- GNN encoder ---
    gnn_hidden_dim: int = 256
    gnn_num_layers: int = 3
    gnn_num_heads: int = 4  # for HGT-style attention
    gnn_architecture: str = "hgt"  # "hgt" | "rgcn"

    # --- attention distillation (paper section 3.2) ---
    teacher_model: TeacherModel = TeacherModel.DOCOPILOT
    cross_teacher_ablation_models: list = [
        TeacherModel.INTERNVL3_38B,
        TeacherModel.QWEN25_VL_32B,
    ]
    distillation_sparsity_topk: int = 8  # edges kept per node after distilling attention -> sparse graph
    distillation_temperature: float = 2.0

    # --- retrieval ---
    retrieval_top_k_nodes: int = 20

    # --- LLM reasoning ---
    reasoning_llm_model: str = "claude-sonnet-5"
    verification_enabled: bool = True

    class Config:
        env_prefix = "DOCU_"
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    """Settings are cached so every module shares one instance."""
    return Settings()
