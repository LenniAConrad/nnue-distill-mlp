#!/usr/bin/env python3
"""Mine large shards (100k positions) with a progress bar and unique filenames."""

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


def eval_fen(index: int, fen: str, stockfish_path: str) -> Tuple[int, str, np.ndarray, float]:
    raw = stockfish_eval.run_stockfish_eval(fen, stockfish_path=stockfish_path)
    _, final_eval = stockfish_eval.parse_eval_output(raw)
    features = stockfish_eval.encode_features(stockfish_eval.chess.Board(fen))
    return index, fen, features, float(final_eval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mine 100k-position shards with Stockfish evals and a progress bar."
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
        default=Path("shards"),
        help="Directory for output shards (default: shards/).",
    )
    parser.add_argument(
        "--stockfish-path", default="stockfish", help="Path to Stockfish binary."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of Stockfish eval worker processes (default: 16).",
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

    shard_size = 100_000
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

    for batch in chunk(fens, shard_size):
        features: List[np.ndarray] = []
        labels: List[float] = []
        fens_batch: List[str] = []

        bar = progress(len(batch))
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(eval_fen, i, fen, args.stockfish_path)
                for i, fen in enumerate(batch)
            ]
            results: List[Tuple[int, str, np.ndarray, float]] = []
            for fut in concurrent.futures.as_completed(futures):
                results.append(fut.result())
                bar.update(1)
        bar.close()

        results.sort(key=lambda x: x[0])  # preserve order within the batch
        for _, fen, feats, label in results:
            features.append(feats)
            labels.append(label)
            fens_batch.append(fen)

        stamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
        uid = uuid.uuid4().hex[:8]
        shard_path = args.out_dir / f"shard_{stamp}_{uid}.npz"
        np.savez_compressed(
            shard_path,
            features=np.stack(features, axis=0).astype(np.float32),
            labels=np.asarray(labels, dtype=np.float32),
            fens=np.asarray(fens_batch, dtype=object),
        )
        print(f"Wrote {shard_path} ({len(batch)} positions)")


if __name__ == "__main__":
    main()
