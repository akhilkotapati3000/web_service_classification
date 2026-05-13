"""
Graph Neural Network models for Semi-Supervised Learning on API classification.
Implements GraphSAGE, GAT, and GCN variants for label propagation.
"""
import logging
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, GCNConv
from torch_geometric.data import Data
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class GraphSAGE(nn.Module):
    """GraphSAGE model for semi-supervised node classification."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, num_layers: int = 2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))

        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)

        x = self.convs[-1](x, edge_index)
        return x


class GAT(nn.Module):
    """Graph Attention Network for semi-supervised node classification."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, num_layers: int = 2, heads: int = 8):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, concat=True))

        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=True))

        self.convs.append(GATConv(hidden_channels * heads, out_channels, heads=heads, concat=False))

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)

        x = self.convs[-1](x, edge_index)
        return x


class GCN(nn.Module):
    """Graph Convolutional Network for semi-supervised node classification."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, num_layers: int = 2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

        self.convs.append(GCNConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)

        x = self.convs[-1](x, edge_index)
        return x


def build_similarity_graph(X: np.ndarray, k: int = 10, threshold: float = 0.5) -> Data:
    """
    Build similarity graph from feature matrix using k-NN and cosine similarity.

    Args:
        X: Feature matrix (N x D)
        k: Number of nearest neighbors
        threshold: Minimum similarity threshold

    Returns:
        PyTorch Geometric Data object with edge_index
    """
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.neighbors import kneighbors_graph

    logger.info("Building similarity graph with k=%d, threshold=%.2f", k, threshold)

    # Compute cosine similarity
    similarity = cosine_similarity(X)

    # Build k-NN graph (undirected)
    knn_graph = kneighbors_graph(similarity, n_neighbors=k, mode='connectivity', include_self=False)
    knn_graph = knn_graph + knn_graph.T  # Make undirected
    knn_graph.data = np.ones(len(knn_graph.data))  # Convert to unweighted

    # Apply similarity threshold
    similarity_sparse = similarity * knn_graph.toarray()
    similarity_sparse[similarity_sparse < threshold] = 0

    # Convert to edge list
    rows, cols = np.where(similarity_sparse > 0)
    # Remove self-loops and duplicates
    mask = rows < cols
    edge_index = np.column_stack([rows[mask], cols[mask]])

    # Convert to torch tensors
    edge_index = torch.tensor(edge_index.T, dtype=torch.long)
    x = torch.tensor(X, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index)
    logger.info("Graph built: %d nodes, %d edges", data.num_nodes, data.num_edges)

    return data


def train_gnn_ssl(model: nn.Module, data: Data, y_ssl: np.ndarray, train_mask: np.ndarray,
                  cfg: ProjectConfig, label_encoder: LabelEncoder) -> nn.Module:
    """
    Train GNN model using semi-supervised learning.

    Args:
        model: GNN model
        data: PyTorch Geometric Data object
        y_ssl: Semi-supervised labels (-1 for unlabeled)
        train_mask: Boolean mask for labeled training samples
        cfg: Configuration
        label_encoder: Label encoder

    Returns:
        Trained model
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    # Convert labels to tensor
    y_tensor = torch.tensor(y_ssl, dtype=torch.long).to(device)
    train_mask = torch.tensor(train_mask, dtype=torch.bool).to(device)

    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)

        # Only compute loss on labeled nodes
        loss = criterion(out[train_mask], y_tensor[train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0:
            logger.info("Epoch %d: Loss = %.4f", epoch, loss.item())

    return model


def predict_gnn(model: nn.Module, data: Data, label_encoder: LabelEncoder) -> Tuple[str, float]:
    """
    Make prediction using trained GNN model.

    Args:
        model: Trained GNN model
        data: Graph data (assuming single node for prediction)
        label_encoder: Label encoder

    Returns:
        Predicted category and confidence
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = data.to(device)

    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        probs = F.softmax(out, dim=1)

        # For single prediction, take first node
        pred_probs = probs[0].cpu().numpy()
        pred_class = np.argmax(pred_probs)
        confidence = pred_probs[pred_class]

        pred_label = label_encoder.inverse_transform([pred_class])[0]

    return pred_label, float(confidence)


def evaluate_gnn(model: nn.Module, data: Data, y_true: np.ndarray, test_mask: np.ndarray,
                 label_encoder: LabelEncoder) -> dict:
    """
    Evaluate GNN model performance.

    Returns:
        Dictionary with evaluation metrics
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = data.to(device)

    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        preds = out.argmax(dim=1).cpu().numpy()

    # Only evaluate on test set
    test_preds = preds[test_mask]
    test_true = y_true[test_mask]

    accuracy = accuracy_score(test_true, test_preds)
    report = classification_report(test_true, test_preds,
                                 target_names=label_encoder.classes_,
                                 output_dict=True)

    return {
        'accuracy': accuracy,
        'macro_f1': report['macro avg']['f1-score'],
        'weighted_f1': report['weighted avg']['f1-score'],
        'classification_report': report
    }
