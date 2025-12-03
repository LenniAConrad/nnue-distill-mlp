#!/usr/bin/env python3
"""Generate Stockfish eval shards from a list of FEN strings.

Each shard is a .npz file containing:
  - features: (N, 781) float32 feature vectors matching RecordDatasetExporter.java
  - labels: (N,) float32 final Stockfish eval (in pawns, white positive)
  - fens: (N,) object array of original FEN strings (for traceability)
"""

import argparse
import math
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np

import stockfish_eval


def read_fens(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def evaluate_fen(fen: str, stockfish_path: str) -> Tuple[np.ndarray, float]:
    raw = stockfish_eval.run_stockfish_eval(fen, stockfish_path=stockfish_path)
    _, final_eval = stockfish_eval.parse_eval_output(raw)
    features = stockfish_eval.encode_features(stockfish_eval.chess.Board(fen))
    return features, float(final_eval)


def shard_batches(items: List[str], shard_size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), shard_size):
        yield items[i : i + shard_size]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Stockfish eval shards from FENs.")
    parser.add_argument("fen_file", type=Path, help="Path to file with one FEN per line.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("shards"),
        help="Directory to write shard_XXXXX.npz files (default: shards/).",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=1024,
        help="Number of positions per shard file (default: 1024).",
    )
    parser.add_argument(
        "--stockfish-path",
        default="stockfish",
        help="Path to Stockfish binary (default: stockfish in PATH).",
    )
    args = parser.parse_args()

    fens = read_fens(args.fen_file)
    if not fens:
        raise SystemExit(f"No FENs found in {args.fen_file}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    total_shards = math.ceil(len(fens) / args.shard_size)

    print(f"Found {len(fens)} FENs; writing {total_shards} shard(s) to {args.out_dir}")

    shard_idx = 0
    for batch in shard_batches(fens, args.shard_size):
        features_batch: List[np.ndarray] = []
        labels_batch: List[float] = []
        fens_batch: List[str] = []

        for fen in batch:
            features, label = evaluate_fen(fen, args.stockfish_path)
            features_batch.append(features)
            labels_batch.append(label)
            fens_batch.append(fen)

        shard_path = args.out_dir / f"shard_{shard_idx:05d}.npz"
        np.savez_compressed(
            shard_path,
            features=np.stack(features_batch, axis=0).astype(np.float32),
            labels=np.asarray(labels_batch, dtype=np.float32),
            fens=np.asarray(fens_batch, dtype=object),
        )
        print(f"Wrote {shard_path} ({len(batch)} positions)")
        shard_idx += 1


if __name__ == "__main__":
    main()
