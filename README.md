Chess MLP distillation (Stockfish NNUE)
=======================================

Goal
----
Distill Stockfish’s NNUE static evaluation into a compact dual-head MLP that outputs both a scalar eval and an 8×8 grid from a 781-feature representation.

Repo layout
-----------
- `scripts/`: all utilities (eval, shard generation, training, export).
- `models/`: trained checkpoints (kept: `mlp_dual_model_wide.pt`).
- `data_archives/`: tar.gz archives of large datasets/shards (excluded from git).
- `requirements.txt`: Python dependencies.

Setup
-----
```
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
Requires a Stockfish binary in PATH (or pass `--stockfish-path`).
Dependencies: Python 3, Stockfish, and the packages listed in `requirements.txt` (`python-chess`, `numpy`, `torch`, `tqdm`).

Key scripts (run from repo root, prefix with `python scripts/…`)
---------------------------------------------------------------
- `stockfish_eval.py`: run Stockfish `eval` on a FEN, print NNUE grid, verify 781-feature encoding.
- `generate_shards.py`: build `.npz` shards (features + scalar labels) from a FEN list.
- `generate_grid_shards.py`: like above plus 8×8 NNUE grids; scans `all_positions_shards/` by default; parallel Stockfish.
- `mine_shards.py`: high-throughput shard miner (100k positions/shard) with multiple Stockfish processes.
- `train_mlp.py`: single-head MLP (scalar only).
- `train_mlp_dual.py`: dual-head MLP (scalar + 64-grid) with mixed precision, grad clip, weight decay, cosine LR option.
- `evaluate_mlp_dual.py`: report scalar/grid MSE on shards.
- `visualize_mlp.py`: inspect sensitivity matrix for a FEN.
- `export_weights.py`: dump PyTorch weights to per-layer text and binary for embedding elsewhere.

Best checkpoint
---------------
- `models/mlp_dual_model_wide.pt` (20 epochs, hidden sizes 1024/768/512 on 20 grid shards) — eval on all shards: scalar MSE ≈ 3.1e-05, grid MSE ≈ 0.123.

Notes
-----
- Large raw data/shards are archived in `data_archives/` and ignored by git; regenerate if needed.
- All labels use Stockfish `eval` (no search). Features follow the 781-float spec from `RecordDatasetExporter.java`/training README.

Common commands
---------------
- Run Stockfish eval:  
  `python scripts/stockfish_eval.py --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"`
- Generate shards from `fens.txt`:  
  `python scripts/generate_shards.py fens.txt --out-dir shards --shard-size 5000 --stockfish-path /usr/games/stockfish`
- Generate grid shards (default scans `all_positions_shards/`):  
  `python scripts/generate_grid_shards.py --out-dir grid_shards --shard-size 100000 --workers 16`
- Train dual-head MLP:  
  `python scripts/train_mlp_dual.py --shards 'grid_shards/shard_*.npz' --epochs 15 --batch-size 512 --val-frac 0.01 --grid-loss-weight 1.0 --num-workers 4 --output mlp_dual_model.pt`
- Evaluate dual-head model:  
  `python scripts/evaluate_mlp_dual.py --shards 'grid_shards/shard_*.npz' --model models/mlp_dual_model_wide.pt --batch-size 2048`
