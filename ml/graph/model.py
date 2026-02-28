"""
FinAccess Graph Model — 2-layer GCN for relational risk scoring.

GCNConv(in, 128) -> ReLU -> Dropout -> GCNConv(128, 64) -> ReLU -> Dropout -> Linear -> Sigmoid.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv
except ImportError:
    Data = GCNConv = None

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None

GRAPH_DATA_PATH = Path("ml/graph/graph_data.pt")
MODEL_PATH = Path("ml/graph/gcn_model.pt")
HIDDEN1 = 128
HIDDEN2 = 64
USE_CPU = True


def _get_device() -> torch.device:
    if USE_CPU:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _dict_to_data(d: dict) -> Data:
    """Convert graph_data dict to PyG Data object."""
    return Data(
        x=d["node_features"],
        edge_index=d["edge_index"],
        edge_attr=d.get("edge_weight", None),
        y=d["labels"],
    )


class GraphModel(nn.Module):
    """
    2-layer GCN: GCNConv -> ReLU -> Dropout -> GCNConv -> ReLU -> Dropout -> Linear -> Sigmoid.
    """

    def __init__(self, num_features: int):
        super().__init__()
        if GCNConv is None:
            raise ImportError("torch_geometric required. pip install torch_geometric")
        self.num_features = num_features
        self.conv1 = GCNConv(num_features, HIDDEN1)
        self.conv2 = GCNConv(HIDDEN1, HIDDEN2)
        self.fc = nn.Linear(HIDDEN2, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        x, edge_index, edge_weight = data.x, data.edge_index, getattr(data, "edge_attr", None)
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_weight)
        x = F.relu(x)
        node_embeddings = self.dropout(x)
        out = self.fc(node_embeddings).squeeze(-1)
        relational_risk_score = torch.sigmoid(out)
        return relational_risk_score, node_embeddings

    def save(self, path: Path | str = MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "num_features": self.num_features,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "GraphModel":
        path = Path(path)
        ckpt = torch.load(path, weights_only=False)
        model = cls(num_features=ckpt["num_features"])
        model.load_state_dict(ckpt["state_dict"])
        return model

    def train_model(
        self,
        graph_data: dict | Data,
        epochs: int = 50,
        lr: float = 5e-3,
        patience: int = 7,
    ) -> "GraphModel":
        """Train with Adam, BCELoss, 80/20 train/val, early stopping."""
        return train_model(self, graph_data, epochs, lr, patience)

    def predict(
        self,
        graph_data: dict | Data,
        node_idx: int | None = None,
    ) -> dict:
        """Return dict with relational_risk_score and top_neighbors (3 most influential)."""
        self.eval()
        data = _dict_to_data(graph_data) if isinstance(graph_data, dict) else graph_data
        device = next(self.parameters()).device
        data = data.to(device)

        with torch.no_grad():
            score, _ = self.forward(data)
            score = score.cpu().numpy()

        if node_idx is not None:
            pred_score = float(score[node_idx])
            top_neighbors = _top_neighbors(self, data, node_idx, device, k=3)
            return {"relational_risk_score": pred_score, "top_neighbors": top_neighbors}

        return {
            "relational_risk_score": [float(s) for s in score],
            "top_neighbors": [],
        }


def _top_neighbors(
    model: GraphModel,
    data: Data,
    node_idx: int,
    device: torch.device,
    k: int = 3,
) -> list[int]:
    """Return k most influential neighbor indices. Uses edge_weight as node importance (XAI)."""
    edge_index = data.edge_index.cpu()
    edge_weight = getattr(data, "edge_attr", None)
    src, dst = edge_index[0], edge_index[1]
    mask = dst == node_idx
    neighbors = src[mask].tolist()
    if not neighbors:
        return []

    if edge_weight is not None:
        w = edge_weight.cpu()
        if w.dim() > 1:
            w = w.squeeze()
        w_masked = w[mask]
        ranked = sorted(zip(neighbors, w_masked.tolist()), key=lambda x: -x[1])
        return [int(n) for n, _ in ranked[:k]]

    return [int(n) for n in neighbors[:k]]


def train_model(
    model: GraphModel,
    graph_data: dict | Data,
    epochs: int = 50,
    lr: float = 5e-3,
    patience: int = 7,
) -> GraphModel:
    device = _get_device()
    model = model.to(device)
    data = _dict_to_data(graph_data) if isinstance(graph_data, dict) else graph_data
    data = data.to(device)

    n = data.x.size(0)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    split = int(0.8 * n)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[idx[:split]] = True
    val_mask[idx[split:]] = True

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    best_auroc = 0.0
    best_state = None
    patience_count = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        score, _ = model(data)
        loss = criterion(score[train_mask], data.y[train_mask].float())
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            score, _ = model(data)
            val_pred = score[val_mask].cpu().numpy()
            val_y = data.y[val_mask].cpu().numpy()
        val_auroc = float(roc_auc_score(val_y, val_pred)) if roc_auc_score else 0.5
        print(f"Epoch {epoch+1}/{epochs}  train_loss={loss.item():.4f}  val_auroc={val_auroc:.4f}")

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Final val AUROC: {best_auroc:.4f}")
    return model


def main() -> None:
    """Load graph, train GCN, save model."""
    if not GRAPH_DATA_PATH.exists():
        print(f"{GRAPH_DATA_PATH} not found. Run: python ml/graph/edges.py")
        return

    data = torch.load(GRAPH_DATA_PATH, weights_only=False)
    num_features = data["node_features"].shape[1]
    model = GraphModel(num_features=num_features)
    print(f"Training GCN (num_features={num_features})...")
    model = model.train_model(data, epochs=50, lr=5e-3, patience=7)
    model.save()
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
