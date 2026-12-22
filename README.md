
# Transformer Chess Engine

An AlphaZero-style chess engine built around a Transformer written from scratch in PyTorch.

**Status:** Work in progress (started Dec 2026). Right now, the repository contains the core neural network backbone and its shape, masking, and gradient sanity checks. The board encoder, supervised pretraining pipeline, PUCT search, and Stockfish Elo benchmarks are next. All issues will be rectified soon.

## Motivation

Standard AlphaZero chess engines rely on convolutional residual towers, which build global board awareness gradually through stacked local receptive fields. Treating the 8x8 board as a 64-token sequence lets every square attend to every other square in a single layer, which maps naturally to long-range piece interactions (rays, pins, skewers, and king safety) without deep receptive-field buildup.

## Architecture (`src/model.py`)

The current model (`ChessTransformer`, ~5.75M parameters under the default `EngineConfig`) is implemented from scratch using PyTorch primitives rather than `nn.TransformerEncoder`.

### Input Representation

Each position is represented as a `(B, 64, 18)` tensor oriented from the canonical perspective of the side to move:

- `0..5`: own pieces (`P, N, B, R, Q, K`)
- `6..11`: opponent pieces (`P, N, B, R, Q, K`)
- `12..15`: castling rights (own K/Q, opponent K/Q), broadcast across all 64 squares
- `16`: en-passant target square indicator
- `17`: normalized halfmove clock (`rule-50 / 100.0`)

### Backbone

- **Tokenization:** Linear projection from 18 input channels to `d_model = 256`, added to learned `(1, 64, 256)` positional embeddings.
- **Transformer blocks:** 6 pre-norm layers using `RMSNorm`, bidirectional multi-head self-attention (`F.scaled_dot_product_attention` with `is_causal=False`, 8 heads), and `SwiGLU` feed-forward blocks (`d_ff = 768`).
- **Initialization:** Normal weight init (`std = 0.02`) with depth-scaled residual output projections ($1 / \sqrt{2L}$) for pre-norm stability.

### Policy and Value Heads

- **Policy head:** A per-square MLP (`256 -> 256 -> 73`, `GELU`) producing `(B, 4672)` logits corresponding to AlphaZero's `64 x 73` move encoding (56 queen-ray moves, 8 knight jumps, and 9 underpromotions per origin square). Illegal moves are masked with `torch.finfo(pol.dtype).min` to stay safe under mixed-precision training.
- **Value head:** A spatially preserving projection (`256 -> 32`, `GELU`) flattened across all 64 squares into an MLP (`2048 -> 256 -> 3`) that predicts 3-class Win/Draw/Loss (WDL) logits. Predicting WDL with cross-entropy gives cleaner gradients on Stockfish evaluations and Lichess outcomes than direct MSE regression.
- **MCTS inference interface:** `ChessTransformer.predict(x, legal_mask)` returns masked policy probabilities and a scalar value $v = P(\text{W}) - P(\text{L}) \in [-1, 1]$ for tree backup.

## Quickstart

Requires Python 3.11+ and PyTorch.

```bash
python src/model.py
```

This runs a self-contained sanity check on a dummy batch: it verifies output tensor shapes, legal-move masking, gradient flow through both heads, and scalar value bounds. Expected output format:

```text
ok | params: 5.75M | loss: 4.1078 | val: [...]

```

## Repository Structure

```text
.
├── README.md
└── src/
    └── model.py    # 64-square Transformer backbone, policy/WDL heads, sanity checks

```

## Roadmap

* [x] Core 64-square Transformer with policy and WDL value heads (`src/model.py`)
* [ ] Canonical board-to-tensor encoder and 4672-move index mapper (`python-chess`)
* [ ] Supervised pretraining pipeline on Lichess games and Stockfish evaluations
* [ ] PUCT-based Monte Carlo Tree Search (MCTS) wired to `predict()`
* [ ] Self-play RL fine-tuning
* [ ] Playing strength benchmarks against Stockfish at fixed Elo levels




Let me know if you want this trimmed even shorter, adjusted for a specific repo name, or if there are any other phrasing rules you want saved to your style profile.

```
