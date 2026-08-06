"""
Converts our pydantic DocumentGraph (models.graph) into a PyTorch Geometric
HeteroData object, and back (node embeddings -> GraphNode.embedding).

Kept separate from encoder.py so both the teacher-distillation trainer and
the plain student-only inference path share one conversion implementation.
"""
from __future__ import annotations

from models.graph import DocumentGraph, EdgeType, NodeType

try:
    import torch
    from torch_geometric.data import HeteroData
except ImportError:  # pragma: no cover - optional dependency, see requirements.txt
    torch = None
    HeteroData = None


def _require_torch_geometric() -> None:
    if torch is None or HeteroData is None:
        raise RuntimeError(
            "torch and torch-geometric are required for GNN encoding. "
            "Run `pip install torch-geometric` (see backend/requirements.txt)."
        )


# Fixed feature dim for the placeholder node features built below. In the
# full pipeline this is replaced by a text encoder (e.g. sentence-transformers,
# already in requirements.txt) run over each node's text - see
# encode_node_text_features().
NODE_FEATURE_DIM = 384


def document_graph_to_hetero_data(graph: DocumentGraph) -> "HeteroData":
    """Build a HeteroData object with one node-store per NodeType and one
    edge-store per (src_type, EdgeType, dst_type) triple, as required by
    heterogeneous convolutions like HGTConv/RGCNConv."""
    _require_torch_geometric()

    data = HeteroData()

    node_id_to_index: dict[str, int] = {}
    nodes_by_type: dict[NodeType, list] = {t: [] for t in NodeType}
    for node in graph.nodes:
        nodes_by_type[node.node_type].append(node)

    for node_type, nodes in nodes_by_type.items():
        if not nodes:
            continue
        for i, node in enumerate(nodes):
            node_id_to_index[node.node_id] = i
        data[node_type.value].x = _node_features(nodes)
        data[node_type.value].node_ids = [n.node_id for n in nodes]  # keep original ids for lookup after encoding

    node_type_by_id = {n.node_id: n.node_type for n in graph.nodes}

    edges_by_triple: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    edge_weights_by_triple: dict[tuple[str, str, str], list[float]] = {}
    for edge in graph.edges:
        src_type = node_type_by_id.get(edge.source_id)
        dst_type = node_type_by_id.get(edge.target_id)
        if src_type is None or dst_type is None:
            continue  # dangling reference, e.g. an unresolved cross-reference

        triple = (src_type.value, edge.edge_type.value, dst_type.value)
        edges_by_triple.setdefault(triple, []).append(
            (node_id_to_index[edge.source_id], node_id_to_index[edge.target_id])
        )
        edge_weights_by_triple.setdefault(triple, []).append(edge.weight)

    for triple, pairs in edges_by_triple.items():
        edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
        data[triple].edge_index = edge_index
        data[triple].edge_weight = torch.tensor(edge_weights_by_triple[triple], dtype=torch.float)

    return data


def _node_features(nodes: list) -> "torch.Tensor":
    """Placeholder random-but-deterministic features until
    encode_node_text_features() (text encoder) is wired in for real runs -
    keeps the graph pipeline runnable end-to-end during scaffolding."""
    _require_torch_geometric()
    return torch.zeros((len(nodes), NODE_FEATURE_DIM), dtype=torch.float)


def encode_node_text_features(nodes: list, model_name: str = "all-MiniLM-L6-v2") -> "torch.Tensor":
    """Real node feature extraction: embed each node's text with a
    sentence-transformers model (already in requirements.txt). Swap this
    in for _node_features once you're running actual experiments -
    left separate because it's a slow path you don't want on every
    conversion during unit testing."""
    _require_torch_geometric()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [node.text or "" for node in nodes]
    embeddings = model.encode(texts, convert_to_tensor=True)
    return embeddings.float()


def write_embeddings_back(graph: DocumentGraph, hetero_data: "HeteroData", embeddings: dict[str, "torch.Tensor"]) -> DocumentGraph:
    """After running the GNN encoder, copy per-node embeddings back onto
    GraphNode.embedding so retrieval/reasoning can consume a plain
    DocumentGraph without needing to know about HeteroData."""
    node_by_id = {n.node_id: n for n in graph.nodes}

    for node_type_value, node_ids in _collect_node_ids(hetero_data):
        node_embeddings = embeddings[node_type_value]
        for i, node_id in enumerate(node_ids):
            node = node_by_id.get(node_id)
            if node is not None:
                node.embedding = node_embeddings[i].detach().cpu().tolist()

    return graph


def _collect_node_ids(hetero_data: "HeteroData"):
    for node_type in hetero_data.node_types:
        yield node_type, hetero_data[node_type].node_ids
