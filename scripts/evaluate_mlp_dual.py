#!/usr/bin/env python3
"""Evaluate a trained dual-head MLP on grid shards."""

import argparse
import glob
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import train_mlp_dual


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dual-head MLP (scalar + grid).")
    parser.add_argument(
        "--shards",
        default="grid_shards/shard_*.npz",
        help="Glob for shard files (default: grid_shards/shard_*.npz).",
    )
    parser.add_argument(
        "--model",
        default="mlp_dual_model.pt",
        help="Path to trained model (default: mlp_dual_model.pt).",
    )
    parser.add_argument("--batch-size", type=int, default=1024, help="Batch size (default: 1024).")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (default: auto).",
    )
    args = parser.parse_args()

    shard_paths = sorted(glob.glob(args.shards))
    dataset = train_mlp_dual.GridShardDataset(shard_paths)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device(args.device)
    checkpoint = torch.load(args.model, map_location=device)
    hidden_sizes = checkpoint.get("hidden_sizes", [768, 512, 256])
    model = train_mlp_dual.DualHeadMLP(hidden_sizes).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    mse = torch.nn.MSELoss(reduction="mean")
    total_scalar = 0.0
    total_grid = 0.0
    count = 0
    for xb, yb_scalar, yb_grid in loader:
        xb = xb.to(device)
        yb_scalar = yb_scalar.to(device)
        yb_grid = yb_grid.to(device)
        pred_scalar, pred_grid = model(xb)
        total_scalar += mse(pred_scalar, yb_scalar).item() * xb.size(0)
        total_grid += mse(pred_grid, yb_grid).item() * xb.size(0)
        count += xb.size(0)

    scalar_mse = total_scalar / max(1, count)
    grid_mse = total_grid / max(1, count)
    print(f"Samples: {count}")
    print(f"Scalar MSE: {scalar_mse:.6f}")
    print(f"Grid MSE:   {grid_mse:.6f}")


if __name__ == "__main__":
    main()
