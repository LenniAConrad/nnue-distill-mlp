#!/usr/bin/env python3
"""Generate shards that include features, scalar eval labels, and 8x8 NNUE grids.

Reads FENs (from a file or all files under a directory), runs Stockfish `eval`
in parallel, and writes shard_XXXXX.npz with features (N,781), labels (N,),
grids (N,8,8), and fens.
"""

import argparse
import concurrent.futures
import datetime as dt
import uuid
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np

import stockfish_eval


def read_fens(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def chunk(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def eval_fen(idx: int, fen: str, stockfish_path: str) -> Tuple[int, str, np.ndarray, float, np.ndarray]:
    raw = stockfish_eval.run_stockfish_eval(fen, stockfish_path=stockfish_path)
    matrix, final_eval = stockfish_eval.parse_eval_output(raw)
    grid = np.asarray(matrix, dtype=np.float32)
    if grid.shape != (8, 8):
        # Pad/truncate defensively to 8x8.
        padded = np.zeros((8, 8), dtype=np.float32)
        for r in range(min(8, grid.shape[0])):
            for c in range(min(8, grid.shape[1])):
                padded[r, c] = grid[r, c]
        grid = padded
    features = stockfish_eval.encode_features(stockfish_eval.chess.Board(fen))
    return idx, fen, features, float(final_eval), grid


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create shards with features, scalar labels, and 8x8 NNUE grids."
    )
    parser.add_argument(
        "--fen-file",
        type=Path,
        help="Single file with one FEN per line. If omitted, all files in fen-dir are used.",
    )
    parser.add_argument(
        "--fen-dir",
        type=Path,
        default=Path("all_positions_shards"),
        help="Directory containing FEN files (default: all_positions_shards).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("grid_shards"),
        help="Directory to write shard_XXXXX.npz (default: grid_shards/).",
    )
    parser.add_argument(
        "--shard-size", type=int, default=1024, help="Positions per shard (default: 1024)."
    )
    parser.add_argument(
        "--stockfish-path", default="stockfish", help="Path to Stockfish binary."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel Stockfish processes (default: 16).",
    )
    args = parser.parse_args()

    fens: List[str] = []
    if args.fen_file:
        fens = read_fens(args.fen_file)
    else:
        if not args.fen_dir.exists():
            raise SystemExit(f"Fen directory not found: {args.fen_dir}")
        for path in sorted(args.fen_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".fen", ".epd", ""}:
                fens.extend(read_fens(path))
    if not fens:
        raise SystemExit("No FENs found.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from tqdm import tqdm

        progress = lambda total: tqdm(total=total, unit="pos")
    except ImportError:
        def progress(total):
            class Simple:
                def __init__(self, total: int):
                    self.total = total
                    self.count = 0

                def update(self, n: int = 1) -> None:
                    self.count += n
                    if self.count % 1000 == 0 or self.count == self.total:
                        print(f"{self.count}/{self.total}")

                def close(self) -> None:
                    pass

            return Simple(total)

    for batch in chunk(fens, args.shard_size):
        features_batch: List[np.ndarray] = []
        labels_batch: List[float] = []
        grids_batch: List[np.ndarray] = []
        fens_batch: List[str] = []

        bar = progress(len(batch))
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(eval_fen, i, fen, args.stockfish_path)
                for i, fen in enumerate(batch)
            ]
            results: List[Tuple[int, str, np.ndarray, float, np.ndarray]] = []
            for fut in concurrent.futures.as_completed(futures):
                results.append(fut.result())
                bar.update(1)
        bar.close()

        results.sort(key=lambda x: x[0])  # keep batch order
        for _, fen, feats, label, grid in results:
            features_batch.append(feats)
            labels_batch.append(label)
            grids_batch.append(grid)
            fens_batch.append(fen)
        # Timestamp for filename in UTC.
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
        uid = uuid.uuid4().hex[:8]
        shard_path = args.out_dir / f"shard_{stamp}_{uid}.npz"
        arrays = dict(
            features=np.stack(features_batch, axis=0).astype(np.float32),
            labels=np.asarray(labels_batch, dtype=np.float32),
            grids=np.stack(grids_batch, axis=0).astype(np.float32),  # shape (N,8,8)
            fens=np.asarray(fens_batch, dtype=object),
        )
        try:
            np.savez_compressed(shard_path, **arrays)
        except ModuleNotFoundError as e:
            # Some Python builds may lack zipfile; fall back to uncompressed .npz.
            print(f"zipfile not available ({e}); saving uncompressed shard.")
            np.savez(shard_path, **arrays)
        print(f"Wrote {shard_path} ({len(batch)} positions)")


if __name__ == "__main__":
    main()
