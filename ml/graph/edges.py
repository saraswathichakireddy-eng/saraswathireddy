"""
FinAccess Graph Builder — Edge construction for PyTorch Geometric.

Strategy 1: Hard edges from shared guarantor/employer/address.
Strategy 2: KNN soft edges (cosine similarity > 0.85), always run as supplement/fallback.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

DATA_DIR = Path("data/processed")
OUTPUT_PATH = Path("ml/graph/graph_data.pt")
TARGET_COL = "__target__"
HARD_EDGE_COLS = ("guarantor_id", "employer_id", "address", "pincode", "branch_id")
KNN_K = 5
SIMILARITY_THRESHOLD = 0.85


def _load_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load processed splits, return (features, labels, feature_cols)."""
    train_path = DATA_DIR / "train_unscaled.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run: python data/pipeline.py"
        )
    dfs = [pd.read_csv(train_path)]
    for name in ("val_unscaled", "test_unscaled"):
        p = DATA_DIR / f"{name}.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    combined = pd.concat(dfs, ignore_index=True)
    feature_cols = [c for c in combined.columns if c != TARGET_COL]
    X = combined[feature_cols].fillna(0).values.astype(np.float32)
    y = combined[TARGET_COL].values.astype(np.int64)
    return X, y, feature_cols


def _hard_edges(df: pd.DataFrame) -> tuple[list[tuple[int, int]], list[float]]:
    """Strategy 1: Connect applicants sharing guarantor_id, employer_id, address, etc."""
    cols_lower = {c.lower(): c for c in df.columns}
    found_cols = [cols_lower[c] for c in HARD_EDGE_COLS if c in cols_lower]
    if not found_cols:
        return [], []

    edges = set()
    for col in found_cols:
        grouped = df.groupby(col)
        for _, grp in grouped:
            nodes = grp.index.tolist()
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    a, b = nodes[i], nodes[j]
                    edges.add((min(a, b), max(a, b)))

    edge_list = []
    for a, b in edges:
        edge_list.append((a, b))
        edge_list.append((b, a))
    weights = [1.0] * len(edge_list)
    return edge_list, weights


def _knn_soft_edges(X: np.ndarray) -> tuple[list[tuple[int, int]], list[float]]:
    """Strategy 2: KNN with cosine similarity > threshold. similarity = 1 - cosine_distance."""
    n = X.shape[0]
    nn = NearestNeighbors(n_neighbors=min(KNN_K + 1, n), metric="cosine")
    nn.fit(X)
    distances, indices = nn.kneighbors(X)
    similarity = 1.0 - distances

    edges_set = set()
    edge_weights = []
    for i in range(n):
        for j_idx, (j, sim) in enumerate(zip(indices[i], similarity[i])):
            if i == j:
                continue
            if sim < SIMILARITY_THRESHOLD:
                continue
            a, b = min(i, j), max(i, j)
            key = (a, b)
            if key not in edges_set:
                edges_set.add(key)
                edge_weights.append((key, sim))

    edge_list = []
    weights = []
    for (a, b), w in edge_weights:
        edge_list.append((a, b))
        edge_list.append((b, a))
        weights.append(float(w))
        weights.append(float(w))
    return edge_list, weights


def build_graph() -> dict:
    """
    Build graph: edge_index, edge_weight, node_features, labels.
    Strategy 1 first; Strategy 2 always as supplement or fallback.
    """
    X, y, _ = _load_data()
    n_nodes, n_features = X.shape

    dfs = [pd.read_csv(DATA_DIR / "train_unscaled.csv")]
    for name in ("val_unscaled", "test_unscaled"):
        p = DATA_DIR / f"{name}.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)

    all_edges = []
    all_weights = []

    hard_edges, hard_weights = _hard_edges(df)
    all_edges.extend(hard_edges)
    all_weights.extend(hard_weights)

    soft_edges, soft_weights = _knn_soft_edges(X)
    existing = {(min(all_edges[i], all_edges[i + 1]), max(all_edges[i], all_edges[i + 1]))
                for i in range(0, len(all_edges), 2)} if all_edges else set()
    for i in range(0, len(soft_edges), 2):
        a, b = soft_edges[i], soft_edges[i + 1]
        key = (min(a, b), max(a, b))
        if key not in existing:
            existing.add(key)
            all_edges.append(a)
            all_edges.append(b)
            all_weights.append(soft_weights[i])
            all_weights.append(soft_weights[i + 1])

    if not all_edges:
        all_edges, all_weights = _knn_soft_edges(X)

    src = [all_edges[i] for i in range(0, len(all_edges), 2)]
    dst = [all_edges[i] for i in range(1, len(all_edges), 2)]
    edge_index = torch.LongTensor([src, dst])
    edge_weight = torch.FloatTensor(all_weights)
    node_features = torch.FloatTensor(X)
    labels = torch.LongTensor(y)

    return {
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "node_features": node_features,
        "labels": labels,
    }


def main() -> None:
    """Build graph, save, print stats."""
    print("Building graph (Strategy 1: hard edges, Strategy 2: KNN soft edges)...")
    data = build_graph()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, OUTPUT_PATH)
    print(f"Saved to {OUTPUT_PATH}")

    edge_index = data["edge_index"]
    n_nodes = data["node_features"].shape[0]
    n_edges = edge_index.shape[1]
    deg = torch.zeros(n_nodes, dtype=torch.long)
    deg.scatter_add_(0, edge_index[0], torch.ones(n_edges, dtype=torch.long))
    avg_degree = deg.float().mean().item()
    isolated = (deg == 0).sum().item()
    pct_isolated = 100 * isolated / n_nodes if n_nodes else 0

    print(f"  num_nodes:     {n_nodes}")
    print(f"  num_edges:     {n_edges}")
    print(f"  avg_degree:    {avg_degree:.2f}")
    print(f"  % isolated:    {pct_isolated:.1f}%")


if __name__ == "__main__":
    main()
