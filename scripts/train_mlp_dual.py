#!/usr/bin/env python3
"""Train a dual-head MLP to predict scalar eval and 8x8 NNUE-style grid.

Inputs: shards produced by generate_grid_shards.py (features, labels, grids).
Outputs: checkpoint with model_state and hidden_sizes; best val grid saved.
"""

import argparse
import glob
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

if hasattr(torch, "amp"):
    autocast = torch.amp.autocast
    GradScaler = torch.amp.GradScaler
else:  # pragma: no cover - fallback for older torch
    from torch.cuda.amp import autocast, GradScaler


class GridShardDataset(Dataset):
    """Load shard_*.npz with features, labels, and grids."""

    def __init__(self, shard_paths: Sequence[str]):
        if not shard_paths:
            raise ValueError("No shard files provided.")
        self.shards: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.cumulative_lengths: List[int] = []
        total = 0
        for path in shard_paths:
            data = np.load(path)
            features = data["features"].astype(np.float32)
            labels = data["labels"].astype(np.float32)
            grids = data["grids"].astype(np.float32)
            if features.shape[0] != labels.shape[0] or features.shape[0] != grids.shape[0]:
                raise ValueError(f"Length mismatch in {path}")
            if grids.shape[1:] != (8, 8):
                raise ValueError(f"Unexpected grid shape in {path}: {grids.shape}")
            self.shards.append((features, labels, grids))
            total += features.shape[0]
            self.cumulative_lengths.append(total)

    def __len__(self) -> int:
        return self.cumulative_lengths[-1]

    def __getitem__(self, idx: int):
        shard_idx = 0
        while idx >= self.cumulative_lengths[shard_idx]:
            shard_idx += 1
        prev_total = 0 if shard_idx == 0 else self.cumulative_lengths[shard_idx - 1]
        local_idx = idx - prev_total
        features, labels, grids = self.shards[shard_idx]
        x = torch.from_numpy(features[local_idx])
        y_scalar = torch.tensor(labels[local_idx])
        y_grid = torch.from_numpy(grids[local_idx]).view(-1)  # flatten 64
        return x, y_scalar, y_grid


class DualHeadMLP(nn.Module):
    def __init__(self, hidden_sizes: Sequence[int]):
        super().__init__()
        layers: List[nn.Module] = []
        in_features = 781
        for h in hidden_sizes:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU())
            in_features = h
        self.backbone = nn.Sequential(*layers)
        self.head_scalar = nn.Linear(in_features, 1)
        self.head_grid = nn.Linear(in_features, 64)

    def forward(self, x: torch.Tensor):
        h = self.backbone(x)
        scalar = self.head_scalar(h).squeeze(1)
        grid = self.head_grid(h)
        return scalar, grid


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, grid_weight: float):
    model.eval()
    mse = nn.MSELoss()
    total_loss = 0.0
    total_scalar = 0.0
    total_grid = 0.0
    count = 0
    with torch.no_grad():
        for xb, yb_scalar, yb_grid in loader:
            xb = xb.to(device)
            yb_scalar = yb_scalar.to(device)
            yb_grid = yb_grid.to(device)
            pred_scalar, pred_grid = model(xb)
            loss_scalar = mse(pred_scalar, yb_scalar)
            loss_grid = mse(pred_grid, yb_grid)
            loss = loss_scalar + grid_weight * loss_grid
            bs = xb.size(0)
            total_loss += loss.item() * bs
            total_scalar += loss_scalar.item() * bs
            total_grid += loss_grid.item() * bs
            count += bs
    denom = max(1, count)
    return (
        total_loss / denom,
        total_scalar / denom,
        total_grid / denom,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train dual-head MLP (scalar eval + 8x8 grid) on grid shards."
    )
    parser.add_argument(
        "--shards",
        default="grid_shards/shard_*.npz",
        help="Glob for shard files (default: grid_shards/shard_*.npz).",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs (default: 2).")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size (default: 512).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-5, help="Adam weight decay (default: 1e-5)."
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient norm clipping (default: 1.0; set 0 to disable).",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.01,
        help="Fraction of data for validation (default: 0.01).",
    )
    parser.add_argument(
        "--grid-loss-weight",
        type=float,
        default=1.0,
        help="Weight for grid loss term (default: 1.0).",
    )
    parser.add_argument(
        "--hidden-sizes",
        type=str,
        default="768,512,256",
        help="Comma-separated hidden sizes for shared trunk (default: 768,512,256).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mlp_dual_model.pt"),
        help="Where to save the best model (default: mlp_dual_model.pt).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (default: auto).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers (default: 4).",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Use torch.cuda.amp for faster training on GPU.",
    )
    parser.add_argument(
        "--cosine-anneal",
        action="store_true",
        help="Use CosineAnnealingLR over total epochs.",
    )
    args = parser.parse_args()

    hidden_sizes = [int(s) for s in args.hidden_sizes.split(",") if s.strip()]

    shard_paths = sorted(glob.glob(args.shards))
    dataset = GridShardDataset(shard_paths)

    val_size = max(1, int(len(dataset) * args.val_frac))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    device = torch.device(args.device)
    model = DualHeadMLP(hidden_sizes).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    if args.cosine_anneal:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None
    mse = nn.MSELoss()
    scaler = GradScaler("cuda", enabled=args.mixed_precision)

    print(
        f"Training on {len(train_set)} samples; validating on {len(val_set)}; "
        f"device={device}; shards={len(shard_paths)}"
    )
    best_val_grid = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = running_scalar = running_grid = 0.0
        count = 0
        for xb, yb_scalar, yb_grid in train_loader:
            xb = xb.to(device)
            yb_scalar = yb_scalar.to(device)
            yb_grid = yb_grid.to(device)
            optimizer.zero_grad()
            with autocast("cuda", enabled=args.mixed_precision):
                pred_scalar, pred_grid = model(xb)
                loss_scalar = mse(pred_scalar, yb_scalar)
                loss_grid = mse(pred_grid, yb_grid)
                loss = loss_scalar + args.grid_loss_weight * loss_grid
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            bs = xb.size(0)
            running_loss += loss.item() * bs
            running_scalar += loss_scalar.item() * bs
            running_grid += loss_grid.item() * bs
            count += bs
        train_loss = running_loss / max(1, count)
        train_scalar = running_scalar / max(1, count)
        train_grid = running_grid / max(1, count)
        val_loss, val_scalar, val_grid = evaluate(
            model, val_loader, device, grid_weight=args.grid_loss_weight
        )
        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} (scalar {train_scalar:.4f}, grid {train_grid:.4f}) | "
            f"val loss {val_loss:.4f} (scalar {val_scalar:.4f}, grid {val_grid:.4f})"
        )
        if scheduler:
            scheduler.step()

        if val_grid < best_val_grid:
            best_val_grid = val_grid
            best_epoch = epoch
            torch.save(
                {"model_state": model.state_dict(), "hidden_sizes": hidden_sizes},
                args.output,
            )
            print(f"Saved new best (val grid {best_val_grid:.4f}) to {args.output}")

    print(f"Best val grid {best_val_grid:.4f} at epoch {best_epoch} (saved to {args.output})")


if __name__ == "__main__":
    main()
