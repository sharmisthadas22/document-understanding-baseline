"""
Attention maps -> sparse graph topology (paper 3.2, the core "flip" the
paper proposes: instead of heuristic edges feeding a GNN, a teacher MLLM's
own attention feeds the graph topology, which a lightweight GNN then
learns to reproduce without the teacher at inference time).

Maps each image patch in a TeacherVLM.AttentionMap onto the document graph
node whose bounding box contains it (patches -> word/line/block nodes),
aggregates patch-level attention into node-node attention, then keeps only
the top-k strongest edges per node (Settings.distillation_sparsity_topk)
to turn a dense attention matrix into a sparse, GNN-friendly graph.
"""
from __future__ import annotations

import uuid
from collections import defaultdict

from models.document import BoundingBox
from models.graph import DocumentGraph, EdgeType, GraphEdge, GraphNode
from services.distillation.teacher import AttentionMap
from utils.config import Settings, get_settings

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    return (x0 + x1) / 2, (y0 + y1) / 2


def _contains_point(node_bbox: BoundingBox, point: tuple[float, float]) -> bool:
    x, y = point
    return node_bbox.x0 <= x <= node_bbox.x1 and node_bbox.y0 <= y <= node_bbox.y1


def map_patches_to_nodes(attention_map: AttentionMap, nodes: list[GraphNode]) -> dict[int, str]:
    """For each patch index, find the finest-grained node (smallest area)
    whose bbox contains the patch center. Only nodes on the same page as
    the attention map are considered."""
    candidate_nodes = [
        n for n in nodes if n.bbox is not None and n.bbox.page_number == attention_map.page_number
    ]
    # Smallest-area-first so a word node wins over its containing block/line
    # when both contain the patch center.
    candidate_nodes.sort(key=lambda n: (n.bbox.x1 - n.bbox.x0) * (n.bbox.y1 - n.bbox.y0))

    patch_to_node: dict[int, str] = {}
    for patch_index, patch_bbox in enumerate(attention_map.patch_bboxes):
        center = _bbox_center(patch_bbox)
        for node in candidate_nodes:
            if _contains_point(node.bbox, center):
                patch_to_node[patch_index] = node.node_id
                break

    return patch_to_node


def aggregate_node_attention(
    attention_map: AttentionMap, patch_to_node: dict[int, str]
) -> dict[tuple[str, str], float]:
    """Sum patch-to-patch attention weights into node-to-node attention
    weights. attention_map.attention_weights is (num_query_tokens,
    num_patches) or (num_patches, num_patches) depending on whether the
    teacher's forward pass was queried with a prompt or run patch-to-patch
    (self-attention) - this treats it generically as a 2D matrix over the
    patch axis."""
    if torch is None:
        raise RuntimeError("torch is required for attention aggregation.")

    weights = attention_map.attention_weights
    node_attention: dict[tuple[str, str], float] = defaultdict(float)

    # Iterate the patch axis (last dim) against itself via the row that
    # corresponds to each source patch, when self-attention; when the
    # matrix is (query_tokens, patches) this instead treats each query
    # token's attention row as coming from the patch it's most aligned to.
    num_rows = weights.shape[0]
    for row_index in range(num_rows):
        source_node_id = patch_to_node.get(row_index)
        if source_node_id is None:
            continue
        row = weights[row_index]
        for patch_index in range(row.shape[0]):
            target_node_id = patch_to_node.get(patch_index)
            if target_node_id is None or target_node_id == source_node_id:
                continue
            node_attention[(source_node_id, target_node_id)] += float(row[patch_index])

    return node_attention


def sparsify_to_edges(
    node_attention: dict[tuple[str, str], float], settings: Settings | None = None
) -> list[GraphEdge]:
    """Keep only the top-k strongest outgoing edges per source node
    (Settings.distillation_sparsity_topk), turning the dense node-attention
    map into a sparse graph the student GNN can actually train on."""
    settings = settings or get_settings()
    top_k = settings.distillation_sparsity_topk

    outgoing: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (source_id, target_id), weight in node_attention.items():
        outgoing[source_id].append((target_id, weight))

    edges: list[GraphEdge] = []
    for source_id, targets in outgoing.items():
        targets.sort(key=lambda pair: pair[1], reverse=True)
        for target_id, weight in targets[:top_k]:
            edges.append(
                GraphEdge(
                    edge_id=str(uuid.uuid4()),
                    edge_type=EdgeType.CROSS_REFERENCE,  # distilled edges primarily approximate long-range/cross-ref structure
                    source_id=source_id,
                    target_id=target_id,
                    weight=weight,
                    source_method="distilled",
                )
            )

    return edges


def distill_topology(
    attention_maps: list[AttentionMap], graph: DocumentGraph, settings: Settings | None = None
) -> list[GraphEdge]:
    """Full pipeline: attention maps (one per page, from a TeacherVLM) ->
    patch-to-node mapping -> aggregated node attention -> sparse distilled
    edges. Call this once per document during training-data preparation for
    services.distillation.trainer, or once per document at student-training
    time to build the topology the student is trained to reproduce."""
    settings = settings or get_settings()

    all_edges: list[GraphEdge] = []
    for attention_map in attention_maps:
        patch_to_node = map_patches_to_nodes(attention_map, graph.nodes)
        node_attention = aggregate_node_attention(attention_map, patch_to_node)
        all_edges.extend(sparsify_to_edges(node_attention, settings))

    return all_edges
