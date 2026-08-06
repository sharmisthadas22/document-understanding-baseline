"""
The distilled student GNN (paper 3.2): a lightweight HeterogeneousGNNEncoder
that runs at inference time WITHOUT the teacher MLLM, having learned to
reproduce the teacher's attention-induced graph topology during training
(services.distillation.trainer).

This is deliberately a thin subclass rather than a separate architecture:
the paper's contribution is *how the topology is learned* (attention
distillation, see services.distillation), not a novel GNN layer. Keeping
teacher and student on the same encoder class also makes the "heuristic vs.
distilled edges" ablation an apples-to-apples comparison.
"""
from __future__ import annotations

from models.graph import DocumentGraph
from services.gnn.encoder import HeterogeneousGNNEncoder, encode_document_graph
from utils.config import Settings, get_settings


class DistilledStudentGNN:
    """Inference-time wrapper: loads a checkpoint trained by
    services.distillation.trainer.DistillationTrainer and exposes the same
    `encode` API as the teacher-free heuristic-edge path, so
    services.retrieval doesn't need to know which topology produced the
    embeddings it's scoring."""

    def __init__(self, checkpoint_path: str | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.checkpoint_path = checkpoint_path
        self._encoder: HeterogeneousGNNEncoder | None = None

    def load(self, metadata: tuple) -> None:
        self._encoder = HeterogeneousGNNEncoder(metadata=metadata, settings=self.settings)
        if self.checkpoint_path:
            import torch

            state_dict = torch.load(self.checkpoint_path, map_location="cpu")
            self._encoder.load_state_dict(state_dict)
            self._encoder.eval()

    def encode(self, graph: DocumentGraph) -> DocumentGraph:
        graph, encoder = encode_document_graph(graph, encoder=self._encoder)
        if self._encoder is None:
            self._encoder = encoder
        return graph
