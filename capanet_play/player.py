"""Turning the network's logits into a move, with the knobs a player can actually feel.

CapaNet is searchless: it scores every legal move once and plays one of them. There is no
depth, no time control and nothing to think about -- so the only things worth exposing are
*which* of the scored moves it is allowed to pick, and how much it is allowed to prefer
the best one.

That makes two knobs sufficient, and they interact in a way worth being precise about:

  top_k        how many of the ranked moves are candidates at all. 1 is pure argmax.
  temperature  how sharply it prefers the better candidates. Applied as p^(1/T) on the
               already-normalised probabilities, so T < 1 sharpens towards the top move
               and T > 1 flattens towards picking uniformly among the candidates.

With top_k = 1 the temperature does nothing, which is why the presets move both together.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from .featurise import FeatureConfig, featurise_position, move_indices
from .featurise.encoding import move_feature_names
from .net import CapaNet


@dataclass(frozen=True)
class Preset:
    name: str
    top_k: int
    temperature: float
    blurb: str


# Three presets, and the honest description of what each does. The centipawn costs are
# deliberately absent: they are measurable with chessnet's score_move_quality.py against
# a Stockfish-annotated position set, and a guessed number here would be worse than none.
PRESETS: tuple[Preset, ...] = (
    Preset(
        "default",
        top_k=1,
        temperature=1.0,
        blurb="Always its top-ranked move. Strongest, and the same every time -- "
        "replay the same position and you get the same move.",
    ),
    Preset(
        "casual",
        top_k=3,
        temperature=0.7,
        blurb="Picks among its top three, strongly favouring the best. Varied games "
        "without obvious giveaways.",
    ),
    Preset(
        "careless",
        top_k=6,
        temperature=1.6,
        blurb="Picks almost evenly among its top six. Noticeably weaker and prone to "
        "real mistakes -- the setting to beat it with, or to see what it nearly played.",
    ),
)
PRESETS_BY_NAME = {p.name: p for p in PRESETS}


class Player:
    def __init__(self, net: CapaNet, seed: int | None = None) -> None:
        self.net = net
        self.config = FeatureConfig(**net.meta["feature_config"])
        self.move_idx = move_indices(self.config)
        names = move_feature_names(self.config)
        self.from_start = names.index("from_a1")
        self.to_start = names.index("to_a1")
        self.rng = np.random.default_rng(seed)

    def features(self, fen: str):
        """The shape `verify.verify_golden` wants, so the check uses the real path."""
        board = chess.Board(fen)
        planes, scalars, feats, legal = featurise_position(board, self.config, self.move_idx)
        return (
            planes,
            scalars,
            feats,
            [m.uci() for m in legal],
            self.from_start,
            self.to_start,
        )

    def rank(self, board: chess.Board) -> list[tuple[chess.Move, float]]:
        """Every legal move with its probability, best first."""
        planes, scalars, feats, legal = featurise_position(board, self.config, self.move_idx)
        if not legal:
            return []
        logits = self.net.logits(planes, scalars, feats, self.from_start, self.to_start)
        # Subtract the max before exponentiating: the logits reach ~12 here, and on a
        # position with a very confident best move the naive exp would still be finite but
        # the habit is worth keeping where a user can reach it.
        shifted = logits - logits.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        order = np.argsort(-probs)
        return [(legal[i], float(probs[i])) for i in order]

    def choose(self, board: chess.Board, preset: Preset) -> tuple[chess.Move, list]:
        ranked = self.rank(board)
        if not ranked:
            raise ValueError("no legal moves")
        if preset.top_k <= 1 or preset.temperature <= 0.0:
            return ranked[0][0], ranked

        candidates = ranked[: preset.top_k]
        weights = np.array([p for _, p in candidates], dtype=np.float64)
        weights = np.power(np.clip(weights, 1e-12, None), 1.0 / preset.temperature)
        total = weights.sum()
        if not np.isfinite(total) or total <= 0.0:
            return ranked[0][0], ranked
        pick = int(self.rng.choice(len(candidates), p=weights / total))
        return candidates[pick][0], ranked
