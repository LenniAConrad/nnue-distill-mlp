#!/usr/bin/env python3
"""Train a small MLP on Stockfish-evaluated shards (.npz).

Inputs: shards from generate_shards.py (features, labels).
Outputs: mlp_model.pt with model_state.
"""

import argparse
import glob
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split


class NPZShardDataset(Dataset):
    """Load multiple shard_XXXXX.npz files and present flat samples."""

    def __init__(self, shard_paths: Sequence[str]):
        if not shard_paths:
            raise ValueError("No shard files provided.")
        self.shards: List[Tuple[np.ndarray, np.ndarray]] = []
        self.cumulative_lengths: List[int] = []
        total = 0
        for path in shard_paths:
            data = np.load(path)
            features = data["features"].astype(np.float32)
            labels = data["labels"].astype(np.float32)
            if features.shape[0] != labels.shape[0]:
                raise ValueError(f"Feature/label length mismatch in {path}")
            self.shards.append((features, labels))
            total += features.shape[0]
            self.cumulative_lengths.append(total)

    def __len__(self) -> int:
        return self.cumulative_lengths[-1]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Find shard containing idx.
        shard_idx = 0
        while idx >= self.cumulative_lengths[shard_idx]:
            shard_idx += 1
        prev_total = 0 if shard_idx == 0 else self.cumulative_lengths[shard_idx - 1]
        local_idx = idx - prev_total
        features, labels = self.shards[shard_idx]
        x = torch.from_numpy(features[local_idx])
        y = torch.tensor(labels[local_idx])
        return x, y


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(781, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    mse = nn.MSELoss()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb).squeeze(1)
            loss = mse(preds, yb)
            total_loss += loss.item() * xb.size(0)
            count += xb.size(0)
    return total_loss / max(1, count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an MLP on Stockfish shards.")
    parser.add_argument(
        "--shards",
        default="shards/shard_*.npz",
        help="Glob for shard files (default: shards/shard_*.npz).",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs (default: 5).")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size (default: 256).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Fraction of data for validation (default: 0.1).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (default: auto-detect).",
    )
    args = parser.parse_args()

    shard_paths = sorted(glob.glob(args.shards))
    dataset = NPZShardDataset(shard_paths)

    val_size = max(1, int(len(dataset) * args.val_frac))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device(args.device)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    print(f"Training on {len(train_set)} samples; validating on {len(val_set)}; device={device}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            preds = model(xb).squeeze(1)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            count += xb.size(0)
        train_loss = running_loss / max(1, count)
        val_loss = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train MSE {train_loss:.4f} | val MSE {val_loss:.4f}")

    # Save final model.
    out_path = Path("mlp_model.pt")
    torch.save({"model_state": model.state_dict()}, out_path)
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
