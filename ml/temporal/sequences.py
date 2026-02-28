"""
FinAccess Temporal Sequences — Engineer (N, T, F) sequences for LSTM/Transformer.

If date columns exist: group by applicant, sort by date, rolling T=12.
Else: synthetic sequences via loan_amount-ordered sliding window (financial trajectory).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA_DIR = Path("data/processed")
OUTPUT_PATH = Path("data/processed/sequences.pt")
TARGET_COL = "__target__"
SEQ_LENGTH = 12
DATE_KEYWORDS = ("date", "time", "month", "year", "day", "created", "applied")


def _detect_date_cols(df: pd.DataFrame) -> list[str]:
    """Return list of date/time column names, if any."""
    found = []
    for col in df.columns:
        if any(kw in col.lower() for kw in DATE_KEYWORDS):
            found.append(col)
        elif df[col].dtype == object:
            try:
                pd.to_datetime(df[col].dropna().head(50))
                found.append(col)
            except Exception:
                pass
    return found


def _load_processed_data() -> tuple[pd.DataFrame, list[str], pd.Series | None]:
    """Load processed splits and return combined X, feature cols, y."""
    train_path = DATA_DIR / "train_unscaled.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run data pipeline first: python data/pipeline.py"
        )
    dfs = [pd.read_csv(train_path)]
    for name in ("val_unscaled", "test_unscaled"):
        p = DATA_DIR / f"{name}.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    combined = pd.concat(dfs, ignore_index=True)
    feature_cols = [c for c in combined.columns if c != TARGET_COL]
    y = combined[TARGET_COL] if TARGET_COL in combined.columns else None
    X = combined[feature_cols]
    return X, feature_cols, y


def _sequences_from_dates(
    df: pd.DataFrame,
    feature_cols: list[str],
    date_col: str,
    applicant_id_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sequences when date column exists: group by applicant, sort by date."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, applicant_id_col])
    grouped = df.groupby(applicant_id_col)
    sequences = []
    lengths = []
    for _, grp in grouped:
        grp = grp.sort_values(date_col)
        feats = grp[feature_cols].values.astype(np.float32)
        L = len(feats)
        lengths.append(min(L, SEQ_LENGTH))
        if L >= SEQ_LENGTH:
            feats = feats[-SEQ_LENGTH:]
        else:
            pad = np.zeros((SEQ_LENGTH - L, feats.shape[1]), dtype=np.float32)
            feats = np.vstack([pad, feats])
        sequences.append(feats)
    seq_arr = np.stack(sequences, axis=0)
    len_arr = np.array(lengths, dtype=np.int64)
    return seq_arr, len_arr


def _sequences_synthetic(
    X: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthetic sequences when no dates: sort by LoanAmount (financial growth proxy),
    sliding window of T=12. Each applicant's sequence = financial trajectory across
    similar applicants (ordered by loan amount). Pad shorter with zeros, truncate longer.
    """
    loan_col = "LoanAmount"
    if loan_col not in X.columns:
        for c in X.columns:
            if "loan" in c.lower() and "amount" in c.lower():
                loan_col = c
                break
        else:
            loan_col = X.columns[0]
    X_sorted = X.sort_values(loan_col, ascending=True).reset_index(drop=True)
    feats = X_sorted[feature_cols].values.astype(np.float32)
    N, F = feats.shape
    sequences = np.zeros((N, SEQ_LENGTH, F), dtype=np.float32)
    lengths = np.zeros(N, dtype=np.int64)
    for i in range(N):
        start = max(0, i - SEQ_LENGTH + 1)
        chunk = feats[start : i + 1]
        L = len(chunk)
        lengths[i] = L
        sequences[i, -L:] = chunk
    return sequences, lengths


def build_sequences() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build sequences tensor (N, T, F) and lengths for pack_padded_sequence.
    Returns (sequences, lengths).
    """
    X, feature_cols, _ = _load_processed_data()
    X = X.fillna(0)
    date_cols = _detect_date_cols(X)
    applicant_id_col = "Loan_ID" if "Loan_ID" in X.columns else None
    for c in ("applicant_id", "Applicant_ID", "id"):
        if c in X.columns:
            applicant_id_col = c
            break

    if date_cols and applicant_id_col and applicant_id_col in X.columns:
        date_col = date_cols[0]
        feature_cols = [c for c in feature_cols if c not in (date_col, applicant_id_col)]
        dfs = [pd.read_csv(DATA_DIR / "train_unscaled.csv")]
        for name in ("val_unscaled", "test_unscaled"):
            p = DATA_DIR / f"{name}.csv"
            if p.exists():
                dfs.append(pd.read_csv(p))
        df_full = pd.concat(dfs, ignore_index=True)
        seq_arr, len_arr = _sequences_from_dates(
            df_full, feature_cols, date_col, applicant_id_col
        )
    else:
        seq_arr, len_arr = _sequences_synthetic(X, feature_cols)

    sequences = torch.from_numpy(seq_arr)
    lengths = torch.from_numpy(len_arr)
    return sequences, lengths


def main() -> None:
    """Build sequences, save, and print summary."""
    print("Building temporal sequences...")
    sequences, lengths = build_sequences()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"sequences": sequences, "lengths": lengths}, OUTPUT_PATH)
    print(f"\nSaved to {OUTPUT_PATH}")
    print(f"Sequences shape: {sequences.shape}  (N, T, F)")
    print(f"Lengths shape:  {lengths.shape}")
    print(f"Sample sequence [0] shape: {sequences[0].shape}")
    print(f"Sample sequence [0] (first timestep, first 5 features): {sequences[0, 0, :5].tolist()}")
    print(f"Sample lengths (first 5): {lengths[:5].tolist()}")


if __name__ == "__main__":
    main()
