"""
FinAccess Temporal Model — Bidirectional LSTM with attention.

Input: (batch, T=12, F). BiLSTM + attention -> 256-dim context -> 64-dim embedding -> risk score.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None

SEQ_PATH = Path("data/processed/sequences.pt")
DATA_DIR = Path("data/processed")
MODEL_PATH = Path("ml/temporal/lstm_model.pt")
HIDDEN_SIZE = 128
NUM_LAYERS = 2
EMBED_SIZE = 64


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Attention(nn.Module):
    """Single-head attention over sequence outputs."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = lstm_out.shape
        scores = self.attn(lstm_out).squeeze(-1)
        mask = torch.arange(seq_len, device=lstm_out.device)[None, :] >= lengths[:, None]
        scores.masked_fill_(mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)
        return context, weights


class TemporalModel(nn.Module):
    """
    BiLSTM with attention: (batch, T, F) -> temporal_risk_score, behavioral_embedding, attention_weights.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bi_hidden = hidden_size * 2

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0,
            bidirectional=True,
        )
        self.attention = Attention(self.bi_hidden)
        self.fc_embed = nn.Linear(self.bi_hidden, EMBED_SIZE)
        self.fc_out = nn.Linear(EMBED_SIZE, 1)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if lengths is None:
            lengths = torch.full((x.size(0),), x.size(1), dtype=torch.long, device=x.device)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        lstm_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        context, attn_weights = self.attention(lstm_out, lengths)
        embed = torch.relu(self.fc_embed(context))
        score = torch.sigmoid(self.fc_out(embed)).squeeze(-1)
        return score, embed, attn_weights

    def save(self, path: Path | str = MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "TemporalModel":
        path = Path(path)
        ckpt = torch.load(path, weights_only=False)
        model = cls(
            input_size=ckpt["input_size"],
            hidden_size=ckpt.get("hidden_size", HIDDEN_SIZE),
            num_layers=ckpt.get("num_layers", NUM_LAYERS),
        )
        model.load_state_dict(ckpt["state_dict"])
        return model

    def predict(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> dict:
        """Return dict with temporal_risk_score (float) and embedding (64-dim list)."""
        self.eval()
        with torch.no_grad():
            if x.dim() == 2:
                x = x.unsqueeze(0)
            device = next(self.parameters()).device
            x = x.to(device)
            if lengths is not None:
                lengths = lengths.to(device)
            score, embed, _ = self.forward(x, lengths)
            score = score.cpu().numpy()
            embed = embed.cpu().numpy()
        if score.size == 1:
            return {"temporal_risk_score": float(score[0]), "embedding": embed[0].tolist()}
        return [{"temporal_risk_score": float(s), "embedding": e.tolist()} for s, e in zip(score, embed)]

    def train_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        lr: float = 1e-3,
        patience: int = 5,
    ) -> "TemporalModel":
        """Train with Adam, BCELoss, early stopping. Returns self (best by val_auroc)."""
        return train_model(self, train_loader, val_loader, epochs, lr, patience)


def _load_data_with_labels() -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Load sequences.pt and align labels (sorted by LoanAmount)."""
    if not SEQ_PATH.exists():
        raise FileNotFoundError(f"{SEQ_PATH} not found. Run: python ml/temporal/sequences.py")
    data = torch.load(SEQ_PATH, weights_only=False)
    sequences = data["sequences"]
    lengths = data["lengths"]
    import pandas as pd

    dfs = [pd.read_csv(DATA_DIR / "train_unscaled.csv")]
    for name in ("val_unscaled", "test_unscaled"):
        p = DATA_DIR / f"{name}.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    combined = pd.concat(dfs, ignore_index=True)
    loan_col = "LoanAmount" if "LoanAmount" in combined.columns else combined.columns[0]
    combined_sorted = combined.sort_values(loan_col, ascending=True).reset_index(drop=True)
    labels = combined_sorted["__target__"].values.astype(np.float32)
    return sequences, lengths, labels


def _get_loaders(
    sequences: torch.Tensor,
    lengths: torch.Tensor,
    labels: np.ndarray,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader]:
    """Split into train/val 85/15 and create loaders."""
    n = len(sequences)
    idx = np.random.RandomState(42).permutation(n)
    split = int(0.85 * n)
    train_idx, val_idx = idx[:split], idx[split:]
    train_ds = TensorDataset(
        sequences[train_idx],
        lengths[train_idx],
        torch.from_numpy(labels[train_idx]),
    )
    val_ds = TensorDataset(
        sequences[val_idx],
        lengths[val_idx],
        torch.from_numpy(labels[val_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    return train_loader, val_loader


def train_model(
    model: TemporalModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 5,
) -> TemporalModel:
    device = _get_device()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    best_auroc = 0.0
    best_state = None
    patience_count = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for seqs, lens, y in train_loader:
            seqs, lens, y = seqs.to(device), lens.to(device), y.to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            score, _, _ = model(seqs, lens)
            loss = criterion(score.unsqueeze(1), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        preds, targets = [], []
        with torch.no_grad():
            for seqs, lens, y in val_loader:
                seqs, lens, y = seqs.to(device), lens.to(device), y.to(device).float()
                score, _, _ = model(seqs, lens)
                loss = criterion(score, y)
                val_loss += loss.item()
                preds.append(score.cpu().numpy())
                targets.append(y.cpu().numpy())
        val_loss /= len(val_loader)
        preds = np.concatenate(preds)
        targets = np.concatenate(targets)
        val_auroc = float(roc_auc_score(targets, preds)) if roc_auc_score else 0.5

        print(f"Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_auroc={val_auroc:.4f}")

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
    return model


def main() -> None:
    """Build sequences, train LSTM, save best model."""
    print("Loading sequences...")
    sequences, lengths, labels = _load_data_with_labels()
    train_loader, val_loader = _get_loaders(sequences, lengths, labels)
    F = sequences.shape[2]
    model = TemporalModel(input_size=F)
    print(f"Training BiLSTM (input_size={F}, hidden={HIDDEN_SIZE}, layers={NUM_LAYERS})...")
    model = model.train_model(train_loader, val_loader)
    model.save()
    print(f"Saved best model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
