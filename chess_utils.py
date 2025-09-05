from __future__ import annotations
import json
from typing import Dict, List, Tuple, Iterable, Optional
import numpy as np
import chess


# =====================
# Board encoding
# =====================
def board_to_matrix(board: chess.Board) -> np.ndarray:
    """
    Encode a chess.Board into a (8, 8, 12) one-hot tensor.
      Channels 0..5  = White [P, N, B, R, Q, K]
      Channels 6..11 = Black [p, n, b, r, q, k]
    Coordinates: a8 -> [0,0], h1 -> [7,7]
    """
    mat = np.zeros((8, 8, 12), dtype=np.int8)
    for square, piece in board.piece_map().items():
        row = 7 - (square // 8)      # a8 is row 0
        col = square % 8
        base = 0 if piece.color else 6
        chan = base + (piece.piece_type - 1)  # P=1..K=6 -> 0..5
        mat[row, col, chan] = 1
    return mat


# =====================
# Dataset builders
# =====================
def create_input_for_nn(games: Iterable[chess.pgn.Game]) -> Tuple[List[np.ndarray], List[str]]:
    """
    For each game, pairs (position BEFORE move, that move's UCI).
    Returns:
      X: list of (8,8,12) arrays
      y: list of UCI strings
    """
    X, y = [], []
    for game in games:
        board = game.board()
        for move in game.mainline_moves():
            arr = board_to_matrix(board)
            # Fail fast if the encoder ever misbehaves:
            if not isinstance(arr, np.ndarray) or arr.shape != (8, 8, 12):
                raise ValueError(f"board_to_matrix produced shape {getattr(arr, 'shape', None)}")
            X.append(arr)
            y.append(move.uci())
            board.push(move)
    return X, y


def build_move_vocab(moves_uci: Iterable[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create stable UCI <-> index mappings from a sequence of UCI strings."""
    uniq = sorted(set(moves_uci))
    move_to_int = {m: i for i, m in enumerate(uniq)}
    int_to_move = {i: m for m, i in move_to_int.items()}
    return move_to_int, int_to_move


def encode_moves(moves_uci: Iterable[str], move_to_int: Dict[str, int]) -> np.ndarray:
    """Map a sequence of UCI strings to integer class IDs (np.int32)."""
    return np.fromiter((move_to_int[m] for m in moves_uci), dtype=np.int32, count=len(list(moves_uci)))


def save_move_map(move_to_int: Dict[str, int], path: str) -> None:
    """Save the UCI->index mapping as JSON."""
    with open(path, "w") as f:
        json.dump(move_to_int, f)


def load_move_map(path: str) -> Dict[str, int]:
    """Load the UCI->index mapping JSON."""
    with open(path, "r") as f:
        d = json.load(f)
    # keys are UCIs (strings), values should be ints; JSON may store them as ints already
    return {str(k): int(v) for k, v in d.items()}


# =====================
# Inference helpers
# =====================
def mask_probs_to_legal(
    probs: np.ndarray,
    move_to_int: Dict[str, int],
    board: chess.Board,
    renormalize: bool = True,
    neginf: float = -1e9,
) -> np.ndarray:
    """
    Given a full-class probability or logit vector from the model (shape (C,)),
    set all non-legal moves to -inf (if logits) or 0 (if probs), then optionally renormalise.

    Returns a vector of the same shape.
    """
    if probs.ndim != 1:
        raise ValueError(f"Expected 1D vector for probs/logits, got shape {probs.shape}")
    C = probs.shape[0]
    masked = probs.astype(np.float32).copy()

    legal_set = {m.uci() for m in board.legal_moves}
    # Determine whether 'probs' look like probabilities (sum ~ 1) or logits (unbounded)
    is_prob_like = np.all(masked >= 0) and np.isfinite(masked).all() and (0.9 <= masked.sum() <= 1.1)

    if is_prob_like:
        # Zero-out non-legal
        for uci, idx in move_to_int.items():
            if uci not in legal_set and 0 <= idx < C:
                masked[idx] = 0.0
        if renormalize:
            s = masked.sum()
            if s > 0:
                masked /= s
        return masked
    else:
        # Treat as logits; set non-legal to large negative
        for uci, idx in move_to_int.items():
            if uci not in legal_set and 0 <= idx < C:
                masked[idx] = neginf
        if renormalize:
            # softmax over legal entries only
            finite = np.isfinite(masked)
            if not finite.any():
                return np.zeros_like(masked)
            masked = masked - np.max(masked[finite])
            ex = np.exp(masked, where=finite, out=np.full_like(masked, 0.0))
            denom = ex.sum()
            if denom > 0:
                masked = ex / denom
            else:
                masked = np.zeros_like(masked)
        return masked


def predict_topk(
    board: chess.Board,
    model,  # Keras model with .predict
    move_to_int: Dict[str, int],
    k: int = 5,
) -> List[Tuple[str, float]]:
    """
    Returns top-k (uci, prob) pairs restricted to legal moves.
    Assumes the model outputs a length-C vector (probabilities or logits).
    """
    legal = list(board.legal_moves)
    if not legal:
        return []

    # Build int->uci mapping once here
    int_to_move = {i: u for u, i in move_to_int.items()}

    x = board_to_matrix(board)[None, ...].astype(np.float32)  # (1,8,8,12)
    raw = model.predict(x, verbose=0)[0]  # (C,)

    masked = mask_probs_to_legal(raw, move_to_int, board, renormalize=True)

    out = []
    for uci, idx in move_to_int.items():
        if uci in {m.uci() for m in legal}:
            p = float(masked[idx])
            if p > 0:
                out.append((uci, p))
    out.sort(key=lambda t: t[1], reverse=True)
    return out[:k]
