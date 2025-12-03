#!/usr/bin/env python3
"""Export dual-head MLP weights to binary and per-layer text files."""

import argparse
from pathlib import Path

import numpy as np
import torch


ORDER = [
    ("w1", "backbone.0.weight"),
    ("b1", "backbone.0.bias"),
    ("w2", "backbone.2.weight"),
    ("b2", "backbone.2.bias"),
    ("w3", "backbone.4.weight"),
    ("b3", "backbone.4.bias"),
    ("wS", "head_scalar.weight"),
    ("bS", "head_scalar.bias"),
    ("wG", "head_grid.weight"),
    ("bG", "head_grid.bias"),
]


def save_text(arr: np.ndarray, path: Path) -> None:
    # For vectors, keep one number per line; for matrices, space-separated rows.
    if arr.ndim == 1:
        np.savetxt(path, arr, fmt="%.7g")
    elif arr.ndim == 2:
        np.savetxt(path, arr, fmt="%.7g")
    else:
        raise ValueError(f"Unexpected ndim={arr.ndim} for {path}")


def save_binary(weight_dict, out_bin: Path) -> None:
    # Binary format: for each array in ORDER, write int32 rows, int32 cols, then float32 row-major.
    with out_bin.open("wb") as f:
        for name, _ in ORDER:
            arr = weight_dict[name].astype("<f4")
            if arr.ndim == 1:
                rows, cols = arr.shape[0], 1
                f.write(np.array([rows, cols], dtype="<i4").tobytes())
                f.write(arr.tobytes(order="C"))
            elif arr.ndim == 2:
                rows, cols = arr.shape
                f.write(np.array([rows, cols], dtype="<i4").tobytes())
                f.write(arr.tobytes(order="C"))
            else:
                raise ValueError(f"Unexpected ndim for {name}: {arr.ndim}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dual-head MLP weights to text and binary.")
    parser.add_argument(
        "--checkpoint",
        default="mlp_dual_model_wide.pt",
        help="Path to PyTorch checkpoint.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("weights_export"),
        help="Output directory (default: weights_export).",
    )
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["model_state"]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    weights = {}
    for name, key in ORDER:
        arr = state[key].cpu().numpy()
        weights[name] = arr
        save_text(arr, args.out_dir / f"{name}.txt")

    save_binary(weights, args.out_dir / "mlp_wide.bin")
    print(f"Wrote weights to {args.out_dir}")


if __name__ == "__main__":
    main()
