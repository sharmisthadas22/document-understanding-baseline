"""
Heterogeneous GNN encoder (paper 3.1: "Heterogeneous GNN encoder (e.g.
R-GCN or HGT) producing node embeddings that capture both local layout and
long-range document structure").

Two architectures are supported behind one interface so the ablation
"does architecture choice matter" is a one-line config change
(Settings.gnn_architecture, utils/config.py):
  - HGT (Heterogeneous Graph Transformer): attention-based, and its learned
    attention weights are what attention_to_graph-distilled topologies are
    compared against structurally.
  - R-GCN: relation-specific linear transforms, the standard heterogeneous
    GNN baseline prior graph-DLA work uses.
"""
from __future__ import annotations

from models.graph import DocumentGraph, NodeType
from services.gnn.graph_conversion import document_graph_to_hetero_data, write_embeddings_back
from utils.config import Settings, get_settings

try:
    import torch
    import torch.nn as nn
    from torch_geometric.nn import HGTConv, RGCNConv
except ImportError:  # pragma: no cover - optional dependency, see requirements.txt
    torch = None
    nn = None
    HGTConv = None
    RGCNConv = None


def _require_torch_geometric() -> None:
    if torch is None:
        raise RuntimeError(
            "torch and torch-geometric are required for the GNN encoder. "
            "Run `pip install torch-geometric` (see backend/requirements.txt)."
        )


class HeterogeneousGNNEncoder(nn.Module if nn else object):
    """Wraps stacked HGT or R-GCN layers over the heterogeneous document
    graph. Call `.forward(hetero_data)` to get per-node-type embeddings,
    or use `encode_document_graph` below for the plain-DocumentGraph
    convenience path."""

    def __init__(self, metadata: tuple, settings: Settings | None = None):
        _require_torch_geometric()
        super().__init__()
        self.settings = settings or get_settings()
        self.metadata = metadata  # (node_types, edge_types) from HeteroData.metadata()

        hidden_dim = self.settings.gnn_hidden_dim
        num_layers = self.settings.gnn_num_layers

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            if self.settings.gnn_architecture == "hgt":
                self.layers.append(
                    HGTConv(hidden_dim, hidden_dim, metadata, heads=self.settings.gnn_num_heads)
                )
            elif self.settings.gnn_architecture == "rgcn":
                num_relations = len(metadata[1])
                self.layers.append(RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations))
            else:
                raise ValueError(f"Unknown gnn_architecture: {self.settings.gnn_architecture}")

        # Projects the placeholder/text-encoder input features (dim ==
        # graph_conversion.NODE_FEATURE_DIM) into the GNN's hidden dim.
        self.input_projection = nn.ModuleDict(
            {node_type: nn.LazyLinear(hidden_dim) for node_type in metadata[0]}
        )

    def forward(self, hetero_data) -> dict[str, "torch.Tensor"]:
        x_dict = {
            node_type: self.input_projection[node_type](hetero_data[node_type].x)
            for node_type in hetero_data.node_types
        }
        edge_index_dict = {
            edge_triple: hetero_data[edge_triple].edge_index for edge_triple in hetero_data.edge_types
        }

        for layer in self.layers:
            if self.settings.gnn_architecture == "hgt":
                x_dict = layer(x_dict, edge_index_dict)
            else:
                # RGCNConv expects a single node feature matrix + edge_type
                # tensor rather than per-type dicts; a real R-GCN run needs
                # a homogeneous-graph flattening pass here (torch_geometric's
                # HeteroData.to_homogeneous()). Left as an integration TODO
                # since HGT is the paper's primary architecture (3.1).
                raise NotImplementedError(
                    "R-GCN path needs HeteroData.to_homogeneous() flattening before RGCNConv "
                    "- see torch_geometric docs. HGT (default) is fully wired."
                )

        return x_dict


def encode_document_graph(
    graph: DocumentGraph, encoder: HeterogeneousGNNEncoder | None = None
) -> tuple[DocumentGraph, HeterogeneousGNNEncoder]:
    """Convenience path: DocumentGraph in, DocumentGraph with
    GraphNode.embedding populated out. Builds a fresh encoder sized to this
    graph's metadata if none is passed in (reuse an existing encoder across
    documents once you're training, rather than reinitializing weights
    per call)."""
    _require_torch_geometric()

    hetero_data = document_graph_to_hetero_data(graph)

    if encoder is None:
        encoder = HeterogeneousGNNEncoder(metadata=hetero_data.metadata())

    with torch.no_grad():
        embeddings = encoder(hetero_data)

    graph = write_embeddings_back(graph, hetero_data, embeddings)
    return graph, encoder
