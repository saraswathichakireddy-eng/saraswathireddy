#!/usr/bin/env python3
"""
FinAccess ML Environment Check — Apple Silicon (M4) compatibility.

Verifies PyTorch MPS, PyTorch Geometric, and required packages.
Run before model development: python setup_check.py
"""

import sys

REQUIRED_PACKAGES = [
    ("xgboost", "xgboost"),
    ("optuna", "optuna"),
    ("shap", "shap"),
    ("lightgbm", "lightgbm"),
    ("scikit-learn", "sklearn"),
]
results = {"pass": [], "fail": [], "versions": {}}


def check_package(display_name: str, import_name: str) -> str | None:
    """Return version string or None if not installed."""
    try:
        mod = __import__(import_name)
        return getattr(mod, "__version__", "?")
    except ImportError:
        return None


def main() -> None:
    print("=" * 60)
    print("FinAccess ML Environment Check (Apple Silicon M4)")
    print("=" * 60)

    # 1 & 2: PyTorch and MPS
    print("\n--- PyTorch & MPS ---")
    torch_version = check_package("torch", "torch")
    if torch_version is None:
        print("PyTorch: NOT INSTALLED")
        results["fail"].append("torch")
    else:
        results["versions"]["torch"] = torch_version
        print(f"PyTorch: {torch_version}")
        try:
            import torch

            mps_available = torch.backends.mps.is_available()
            print(f"MPS available: {mps_available}")
            if mps_available:
                device = torch.device("mps")
                a = torch.randn(10, 10, device=device)
                b = torch.randn(10, 10, device=device)
                c = torch.matmul(a, b)
                assert c.shape == (10, 10)
                print("MPS matrix multiply: PASS")
            else:
                print("MPS matrix multiply: SKIP (MPS not available)")
        except Exception as e:
            print(f"MPS matrix multiply: FAIL — {e}")
            print("  (PyTorch will fall back to CPU — slower but functional)")

    # 3: PyTorch Geometric
    print("\n--- PyTorch Geometric ---")
    pyg_version = check_package("torch_geometric", "torch_geometric")
    if pyg_version is None:
        print("torch_geometric: NOT INSTALLED")
        results["fail"].append("torch_geometric")
    else:
        results["versions"]["torch_geometric"] = pyg_version
        print(f"torch_geometric: {pyg_version}")

    # 4: Required packages version table
    print("\n--- Required Packages (Version Table) ---")
    print(f"  {'Package':<20} {'Version':<15} {'Status'}")
    print("  " + "-" * 45)
    for display_name, import_name in REQUIRED_PACKAGES:
        v = check_package(display_name, import_name)
        if v is None:
            results["fail"].append(display_name)
            results["versions"][display_name] = "MISSING"
            print(f"  {display_name:<20} {'-':<15} MISSING")
        else:
            results["versions"][display_name] = v
            results["pass"].append(display_name)
            print(f"  {display_name:<20} {v:<15} OK")

    # 5: Device for training
    print("\n--- Training Device ---")
    try:
        import torch

        if torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    except ImportError:
        device = "cpu"
    print(f"  Will use: {device}")

    # Summary and install commands
    print("\n" + "=" * 60)
    missing = results["fail"]
    if missing:
        print("MISSING PACKAGES — Install with:")
        core = [p for p in missing if p not in ("torch", "torch_geometric")]
        if core:
            print(f"  pip install {' '.join(core)}")
        if "torch" in missing:
            print("  pip install torch  # PyTorch (Apple Silicon MPS support)")
        if "torch_geometric" in missing:
            print("  pip install torch_geometric  # Install after torch")
        sys.exit(1)
    else:
        print("All checks passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
