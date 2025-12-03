#!/usr/bin/env python3
"""Run Stockfish's `eval` command and expose features + labels for training."""

import argparse
import re
import subprocess
from typing import List, Tuple

import chess
import numpy as np

# Mapping matches RecordDatasetExporter.java: white P,N,B,R,Q,K then black p,n,b,r,q,k.
PIECE_TO_CHANNEL = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}


def encode_features(board: chess.Board) -> np.ndarray:
    """Return the 781-float feature vector described in the README and Java exporter."""
    features: List[float] = []

    # Board: A8 -> H1, 12 channels per square.
    for rank in range(7, -1, -1):
        for file in range(8):
            square = chess.square(file, rank)
            channels = [0.0] * 12
            piece = board.piece_at(square)
            if piece:
                channels[PIECE_TO_CHANNEL[(piece.piece_type, piece.color)]] = 1.0
            features.extend(channels)

    # Castling rights: White K, White Q, Black K, Black Q.
    features.append(1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0)
    features.append(1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0)
    features.append(1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0)
    features.append(1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0)

    # En-passant file bits a-h (one hot if ep_square is set).
    ep_square = board.ep_square
    for file in range(8):
        features.append(
            1.0 if ep_square is not None and chess.square_file(ep_square) == file else 0.0
        )

    # Side to move: +1.0 white, -1.0 black.
    features.append(1.0 if board.turn == chess.WHITE else -1.0)

    return np.asarray(features, dtype=np.float32)


def run_stockfish_eval(fen: str, stockfish_path: str = "stockfish") -> str:
    """Run Stockfish's eval command for a FEN and return the raw output."""
    commands = "\n".join(
        [
            "uci",
            "isready",
            f"position fen {fen}",
            "eval",
            "quit",
            "",
        ]
    )
    return subprocess.check_output(
        [stockfish_path],
        input=commands,
        text=True,
        stderr=subprocess.STDOUT,
    )


def parse_eval_output(raw: str) -> Tuple[List[List[float]], float]:
    """Extract the 8x8 NNUE piece-value matrix and final evaluation (pawns)."""
    lines = raw.splitlines()

    # Parse final evaluation.
    final_eval = 0.0
    for line in lines:
        if line.strip().startswith("Final evaluation"):
            match = re.search(r"([-+]?\\d+\\.\\d+)", line)
            if match:
                final_eval = float(match.group(1))
            break

    # Parse NNUE derived piece values grid.
    matrix: List[List[float]] = []
    try:
        start = lines.index(" NNUE derived piece values:")
    except ValueError:
        return matrix, final_eval

    idx = start + 1
    while idx < len(lines):
        line = lines[idx]
        if line.startswith(" NNUE network contributions"):
            break
        stripped = line.strip()
        # Piece rows (with letters or blanks) contain no digits; the next line has the values.
        if stripped.startswith("|") and not stripped.startswith("+") and not re.search(r"\d", stripped):
            if idx + 1 < len(lines):
                value_line = lines[idx + 1]
                cells = [cell.strip() for cell in value_line.split("|")[1:-1]]
                if len(cells) == 8:
                    row: List[float] = []
                    for cell in cells:
                        row.append(float(cell) if cell else 0.0)
                    matrix.append(row)
            idx += 1  # Skip the value line in the next iteration.
        idx += 1

    # Ensure we always return 8 rows (ranks 8 -> 1), padding empties if needed.
    while len(matrix) < 8:
        matrix.append([0.0] * 8)

    return matrix, final_eval


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stockfish 'eval' and generate (features, label, eval grid)."
    )
    parser.add_argument(
        "--fen",
        default=chess.STARTING_FEN,
        help="FEN string to evaluate (default: startpos).",
    )
    parser.add_argument(
        "--stockfish-path",
        default="stockfish",
        help="Path to the stockfish binary (default: stockfish on PATH).",
    )
    args = parser.parse_args()

    board = chess.Board(args.fen)
    features = encode_features(board)
    matrix, final_eval = parse_eval_output(run_stockfish_eval(args.fen, args.stockfish_path))

    print(f"FEN: {args.fen}")
    print(f"Feature length: {len(features)} (expected 781)")
    print(f"Label (final eval in pawns): {final_eval:+.2f}")
    print("NNUE derived piece values (rank 8 to rank 1):")
    for row in matrix:
        print(" ".join(f"{val:+5.2f}" for val in row))


if __name__ == "__main__":
    main()
