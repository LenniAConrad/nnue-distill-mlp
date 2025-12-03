#!/usr/bin/env python3
"""Visualize MLP evaluation and per-square sensitivities in an 8x8 matrix."""

import argparse
from pathlib import Path
from typing import List

import torch
import chess

import stockfish_eval
import train_mlp


def square_sensitivity(grad: torch.Tensor) -> List[float]:
    """Sum absolute gradient per square across 12 channels."""
    assert grad.shape[0] == 781
    values: List[float] = []
    idx = 0
    for _rank in range(8):
        for _file in range(8):
            cell = grad[idx : idx + 12]
            values.append(float(cell.abs().sum().item()))
            idx += 12
    # skip castling (4), ep (8), stm (1) -> idx ends at 781
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show MLP eval and an 8x8 sensitivity matrix (rank 8 -> 1)."
    )
    parser.add_argument("--model", default="mlp_model.pt", help="Path to trained model.")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="FEN to evaluate.")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu")
    model = train_mlp.build_model()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    features = stockfish_eval.encode_features(chess.Board(args.fen))
    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
    x.requires_grad_()

    pred = model(x).squeeze(0)
    pred.backward()
    grad = x.grad.squeeze(0).detach()

    per_square = square_sensitivity(grad)
    matrix = []
    idx = 0
    for _rank in range(8):
        row = per_square[idx : idx + 8]
        matrix.append(row)
        idx += 8

    print(f"FEN: {args.fen}")
    print(f"Predicted eval (pawns): {float(pred.item()):+.3f}")
    print("Sensitivity matrix (abs grad sum per square, rank 8 to rank 1):")
    for row in matrix:
        print(" ".join(f"{v:6.3f}" for v in row))


if __name__ == "__main__":
    main()
