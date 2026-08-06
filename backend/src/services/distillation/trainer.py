"""
Distillation training loop (paper 3.2): teacher attention -> distilled
sparse topology (attention_to_graph.py) -> train the student GNN
(services.gnn.student_model) to reproduce that topology and the teacher's
downstream task behavior, so at inference the teacher MLLM is no longer
needed at all.

Two losses, matching the paper's "efficiency/accuracy tradeoff story":
  - topology loss: student's learned HGT attention should match the
    teacher-distilled edge weights (structure distillation).
  - task loss: student + downstream heads (services.reasoning) should match
    teacher answers on the same QA/extraction examples (behavior distillation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from models.graph import DocumentGraph
from services.distillation.attention_to_graph import distill_topology
from services.distillation.teacher import TeacherVLM
from services.gnn.encoder import HeterogeneousGNNEncoder
from services.gnn.graph_conversion import document_graph_to_hetero_data
from utils.config import Settings, get_settings

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("torch is required for distillation training (see backend/requirements.txt).")


@dataclass
class DistillationExample:
    """One training example: a document graph (heuristic edges from
    services.graph_construction) paired with page images for the teacher
    to attend over."""

    graph: DocumentGraph
    page_images: list  # list[PIL.Image.Image], one per page, aligned to graph pages


@dataclass
class DistillationConfig:
    learning_rate: float = 1e-4
    num_epochs: int = 10
    topology_loss_weight: float = 1.0
    task_loss_weight: float = 1.0


@dataclass
class DistillationTrainer:
    teacher: TeacherVLM
    student: HeterogeneousGNNEncoder
    config: DistillationConfig = field(default_factory=DistillationConfig)
    settings: Settings = field(default_factory=get_settings)

    def prepare_distilled_graph(self, example: DistillationExample) -> DocumentGraph:
        """Run the teacher once per document to get attention-distilled
        edges, merged onto the heuristic-edge graph so the student trains
        on heuristic + distilled edges together (the paper's ablation
        compares heuristic-only vs. distilled-only vs. both)."""
        attention_maps = [
            self.teacher.extract_attention(
                page_image=image,
                page_number=page_index + 1,
                prompt="Describe the structure and content of this document page.",
            )
            for page_index, image in enumerate(example.page_images)
        ]
        distilled_edges = distill_topology(attention_maps, example.graph, self.settings)

        merged_graph = example.graph.model_copy(deep=True)
        merged_graph.edges.extend(distilled_edges)
        return merged_graph

    def topology_loss(self, student_attention: "torch.Tensor", teacher_edge_weights: "torch.Tensor") -> "torch.Tensor":
        """KL divergence between the student's learned attention
        distribution and the (softmax-normalized) teacher-distilled edge
        weights over the same edge set."""
        _require_torch()
        student_log_probs = F.log_softmax(student_attention / self.settings.distillation_temperature, dim=-1)
        teacher_probs = F.softmax(teacher_edge_weights / self.settings.distillation_temperature, dim=-1)
        return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")

    def train(self, examples: list[DistillationExample]) -> None:
        """Skeleton training loop. Downstream task loss (QA/extraction
        accuracy vs. teacher answers) needs services.reasoning wired on top
        of the student's node embeddings - left as an integration point
        here rather than duplicated, since services.reasoning.llm_reasoner
        already defines that path for inference."""
        _require_torch()
        optimizer = torch.optim.AdamW(self.student.parameters(), lr=self.config.learning_rate)

        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            for example in examples:
                distilled_graph = self.prepare_distilled_graph(example)
                hetero_data = document_graph_to_hetero_data(distilled_graph)

                optimizer.zero_grad()
                _ = self.student(hetero_data)  # node embeddings; topology loss needs the student's attention weights, not just embeddings

                # TODO: HGTConv doesn't expose attention weights via its
                # standard forward() return value - either subclass HGTConv
                # to capture them via a forward hook, or compute an
                # embedding-similarity proxy loss (cosine sim between
                # connected-node embeddings vs. teacher edge weight) as a
                # simpler stand-in for true attention-weight matching.
                loss = torch.tensor(0.0, requires_grad=True)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss)

            print(f"[distillation] epoch {epoch + 1}/{self.config.num_epochs} loss={epoch_loss:.4f}")
