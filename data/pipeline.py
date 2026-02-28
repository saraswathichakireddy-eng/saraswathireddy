"""
FinAccess Data Pipeline — Preprocessing and train/val/test split.

Based on EDA: target=Loan_Status, no date columns, ordinal=Dependents/Education,
categorical=Gender/Married/Self_Employed/Property_Area, numeric=ApplicantIncome etc.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Configure for your dataset (override based on EDA) ---
TARGET_COL = "Loan_Status"
DATE_COLS = []  # e.g. ["Application_Date"] — none in this dataset
ID_COLS = ["Loan_ID"]
ORDINAL_COLS = ["Dependents", "Education"]
ORDINAL_CATEGORIES = [
    ["0", "1", "2", "3", "MISSING"],  # Dependents: 0,1,2,3 (map 3+ -> 3)
    ["Not Graduate", "Graduate", "MISSING"],  # Education
]
NUMERIC_COLS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]
MISSING_THRESHOLD = 0.40
CARDINALITY_THRESHOLD = 15
RANDOM_STATE = 42


class FinAccessPipeline:
    """
    Preprocessing pipeline: load, drop high-missing, impute, encode, scale,
    stratified split, save splits and fitted pipeline.
    """

    def __init__(
        self,
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
        target_col: str = TARGET_COL,
        date_cols: list | None = None,
        ordinal_cols: list | None = None,
        ordinal_categories: list | None = None,
        missing_threshold: float = MISSING_THRESHOLD,
        cardinality_threshold: int = CARDINALITY_THRESHOLD,
    ):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.target_col = target_col
        self.date_cols = date_cols or []
        self.ordinal_cols = ordinal_cols or ORDINAL_COLS
        self.ordinal_categories = ordinal_categories or ORDINAL_CATEGORIES
        self.missing_threshold = missing_threshold
        self.cardinality_threshold = cardinality_threshold
        self.dropped_cols_: list[str] = []
        self.feature_cols_: list[str] = []
        self.numeric_cols_: list[str] = []
        self.cat_low_cols_: list[str] = []
        self.cat_high_cols_: list[str] = []
        self.pipeline_ = None
        self._target_encoders_ = {}
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_csv_path(self) -> Path:
        """Find raw CSV (data/raw or Dataset fallback)."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        candidates = [
            self.raw_dir / "train_u6lujuX_CVtuZ9i.csv",
            self.raw_dir / "train.csv",
            Path("Dataset/train_u6lujuX_CVtuZ9i.csv"),
            Path("../Dataset/train_u6lujuX_CVtuZ9i.csv"),
        ]
        for p in candidates:
            if p.exists():
                logger.info("Loading from: %s", p)
                return p
        raise FileNotFoundError(
            f"No CSV found. Place train CSV in {self.raw_dir}/ or Dataset/"
        )

    def _load(self) -> pd.DataFrame:
        path = self._resolve_csv_path()
        df = pd.read_csv(path)
        logger.info("Loaded shape: %s", df.shape)
        return df

    def _drop_high_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        to_drop = []
        for col in df.columns:
            if col == self.target_col:
                continue
            pct = df[col].isnull().sum() / n
            if pct > self.missing_threshold:
                to_drop.append(col)
        if to_drop:
            self.dropped_cols_.extend(to_drop)
            logger.info("Dropped columns (>%.0f%% missing): %s", self.missing_threshold * 100, to_drop)
        return df.drop(columns=[c for c in to_drop if c in df.columns])

    def _engineer_temporal(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.date_cols:
            return df
        df = df.copy()
        for col in self.date_cols:
            if col not in df.columns:
                continue
            ser = pd.to_datetime(df[col], errors="coerce")
            max_date = ser.max()
            df[f"{col}_days_since"] = (max_date - ser).dt.days
            df[f"{col}_month"] = ser.dt.month
            df[f"{col}_is_recent_6m"] = (max_date - ser).dt.days <= 180
        return df

    def _preprocess_dependents(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Dependents" not in df.columns:
            return df
        df = df.copy()
        df["Dependents"] = df["Dependents"].astype(str).str.replace("3+", "3").replace("nan", np.nan)
        return df

    def _classify_columns(self, df: pd.DataFrame) -> None:
        """Classify cols into numeric, ordinal, categorical (low/high cardinality)."""
        exclude = {self.target_col} | set(ID_COLS) | set(self.dropped_cols_)
        if self.date_cols:
            exclude |= set(self.date_cols)
        remaining = [c for c in df.columns if c not in exclude]
        self.numeric_cols_ = [
            c for c in remaining
            if c in NUMERIC_COLS or pd.api.types.is_numeric_dtype(df[c])
        ]
        self.cat_low_cols_ = []
        self.cat_high_cols_ = []
        for c in remaining:
            if c in self.numeric_cols_ or c in self.ordinal_cols:
                continue
            if df[c].dtype == object or df[c].dtype.name == "category":
                n = df[c].nunique()
                if n > self.cardinality_threshold:
                    self.cat_high_cols_.append(c)
                else:
                    self.cat_low_cols_.append(c)
        self.feature_cols_ = self.numeric_cols_ + self.ordinal_cols + self.cat_low_cols_ + self.cat_high_cols_
        logger.info("Numeric: %s | Ordinal: %s | Cat low: %s | Cat high: %s",
                    self.numeric_cols_, self.ordinal_cols, self.cat_low_cols_, self.cat_high_cols_)

    def _impute(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.numeric_cols_:
            if c in X.columns and X[c].isnull().any():
                X[c] = X[c].fillna(X[c].median())
        for c in self.ordinal_cols + self.cat_low_cols_ + self.cat_high_cols_:
            if c in X.columns and X[c].isnull().any():
                X[c] = X[c].fillna("MISSING")
        return X

    def _encode(self, X: pd.DataFrame, y: pd.Series | None = None, fit: bool = True) -> pd.DataFrame:
        X = X.copy()
        cols_ord = [c for c in self.ordinal_cols if c in X.columns]
        for c in cols_ord:
            X[c] = X[c].astype(str).replace("nan", "MISSING")
        if cols_ord:
            cat_lists = self.ordinal_categories[: len(cols_ord)]
            oe = OrdinalEncoder(
                categories=cat_lists,
                handle_unknown="use_encoded_value",
                encoded_missing_value=-1,
                # sklearn>=1.3 requires explicit unknown_value when using
                # "use_encoded_value"; ensure it's an int or np.nan.
                unknown_value=-1,
            )
            if fit:
                self._ordinal_encoder_ = oe
                X[cols_ord] = oe.fit_transform(X[cols_ord])
            else:
                X[cols_ord] = self._ordinal_encoder_.transform(X[cols_ord])

        if self.cat_low_cols_:
            cols = [c for c in self.cat_low_cols_ if c in X.columns]
            if cols:
                ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                if fit:
                    self._onehot_encoder_ = ohe
                    enc = ohe.fit_transform(X[cols])
                    names = ohe.get_feature_names_out(cols)
                else:
                    enc = self._onehot_encoder_.transform(X[cols])
                    names = self._onehot_encoder_.get_feature_names_out(cols)
                X = X.drop(columns=cols)
                for i, n in enumerate(names):
                    X[n] = enc[:, i]

        if self.cat_high_cols_ and y is not None:
            try:
                from sklearn.preprocessing import TargetEncoder
            except ImportError:
                logger.warning("TargetEncoder (sklearn>=1.3) not found; using OneHotEncoder for high-card cols")
                for c in self.cat_high_cols_:
                    if c in X.columns and X[c].nunique() <= self.cardinality_threshold * 2:
                        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                        if fit:
                            self._target_encoders_[c] = ohe
                            X[c] = ohe.fit_transform(X[[c]])[:, 0]
                        else:
                            X[c] = self._target_encoders_[c].transform(X[[c]])[:, 0]
                return X
            for c in self.cat_high_cols_:
                if c not in X.columns:
                    continue
                te = TargetEncoder(smooth="auto", target_type="binary")
                if fit:
                    self._target_encoders_[c] = te
                    X[c] = te.fit_transform(X[[c]], y).squeeze()
                else:
                    X[c] = self._target_encoders_[c].transform(X[[c]]).squeeze()
        return X

    def _scale(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        num_cols = [c for c in X.columns if c in self.numeric_cols_]
        if not num_cols:
            return X
        if fit:
            self._scaler = StandardScaler()
            X = X.copy()
            X[num_cols] = self._scaler.fit_transform(X[num_cols])
        else:
            X = X.copy()
            X[num_cols] = self._scaler.transform(X[num_cols])
        return X

    def _build_preprocessor(self) -> None:
        """Build the sklearn pipeline for transform on new data."""
        numeric_transformer = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        ordinal_transformer = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("encode", OrdinalEncoder(
                categories=self.ordinal_categories,
                handle_unknown="use_encoded_value",
                encoded_missing_value=-1,
                unknown_value=-1,
            )),
        ])
        onehot_transformer = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("encode", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ])
        transformers = []
        if self.numeric_cols_:
            transformers.append(("num", numeric_transformer, self.numeric_cols_))
        if self.ordinal_cols:
            ord_cols = [c for c in self.ordinal_cols if c in self.feature_cols_]
            if ord_cols:
                transformers.append(("ord", ordinal_transformer, ord_cols))
        if self.cat_low_cols_:
            transformers.append(("cat", onehot_transformer, self.cat_low_cols_))
        if transformers:
            self.pipeline_ = ColumnTransformer(transformers, remainder="drop")
        else:
            self.pipeline_ = None

    def run(self) -> dict:
        """Run full pipeline: load, preprocess, split, save. Returns split info."""
        df = self._load()
        df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
        df = self._drop_high_missing(df)
        df = self._engineer_temporal(df)
        df = self._preprocess_dependents(df)

        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found. Columns: {list(df.columns)}")
        y = (df[self.target_col].astype(str).str.upper().str.strip() == "Y").astype(int)
        X = df.drop(columns=[self.target_col])

        self._classify_columns(X)
        X = X[self.feature_cols_]
        numeric_medians_ = {c: X[c].median() for c in self.numeric_cols_ if c in X.columns}
        X = self._impute(X)
        X = self._encode(X, y=y, fit=True)
        X_unscaled = X.copy()
        X = self._scale(X, fit=True)

        self._build_preprocessor()

        X["__target__"] = y.values
        X_unscaled["__target__"] = y.values

        idx = np.arange(len(X))
        train_idx, rest_idx = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=RANDOM_STATE
        )
        val_idx, test_idx = train_test_split(
            rest_idx, test_size=0.50, stratify=y.iloc[rest_idx], random_state=RANDOM_STATE
        )
        train = X.iloc[train_idx]
        val = X.iloc[val_idx]
        test = X.iloc[test_idx]
        train_u = X_unscaled.iloc[train_idx]
        val_u = X_unscaled.iloc[val_idx]
        test_u = X_unscaled.iloc[test_idx]

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        train.to_csv(self.processed_dir / "train.csv", index=False)
        val.to_csv(self.processed_dir / "val.csv", index=False)
        test.to_csv(self.processed_dir / "test.csv", index=False)
        train_u.to_csv(self.processed_dir / "train_unscaled.csv", index=False)
        val_u.to_csv(self.processed_dir / "val_unscaled.csv", index=False)
        test_u.to_csv(self.processed_dir / "test_unscaled.csv", index=False)

        pipeline_save = {
            "pipeline": self.pipeline_,
            "target_encoders": getattr(self, "_target_encoders_", {}),
            "ordinal_encoder": getattr(self, "_ordinal_encoder_", None),
            "onehot_encoder": getattr(self, "_onehot_encoder_", None),
            "scaler": getattr(self, "_scaler", None),
            "feature_cols": self.feature_cols_,
            "numeric_cols": self.numeric_cols_,
            "ordinal_cols": self.ordinal_cols,
            "ordinal_categories": self.ordinal_categories,
            "cat_low_cols": self.cat_low_cols_,
            "cat_high_cols": self.cat_high_cols_,
            "target_col": self.target_col,
            "numeric_medians": numeric_medians_,
        }
        joblib.dump(pipeline_save, self.processed_dir / "pipeline.pkl")
        logger.info("Saved pipeline to %s", self.processed_dir / "pipeline.pkl")

        info = {
            "train": (len(train), train["__target__"].value_counts().to_dict()),
            "val": (len(val), val["__target__"].value_counts().to_dict()),
            "test": (len(test), test["__target__"].value_counts().to_dict()),
            "dropped_cols": self.dropped_cols_,
        }
        return info


def main() -> None:
    """Run the full pipeline and print split summary."""
    pipe = FinAccessPipeline()
    info = pipe.run()
    print("\n" + "=" * 50)
    print("Pipeline Summary")
    print("=" * 50)
    if info["dropped_cols"]:
        print(f"Dropped (>40%% missing): {info['dropped_cols']}")
    for split in ["train", "val", "test"]:
        n, counts = info[split]
        pct_y = counts.get(1, 0) / n * 100 if n else 0
        print(f"{split}: n={n}, class_balance: {counts} (Y={pct_y:.1f}%)")
    print("=" * 50)
    print(f"Outputs: {pipe.processed_dir}/train.csv, val.csv, test.csv")
    print(f"Unscaled (XGBoost): train_unscaled.csv, val_unscaled.csv, test_unscaled.csv")
    print(f"Pipeline: {pipe.processed_dir}/pipeline.pkl")


if __name__ == "__main__":
    main()
