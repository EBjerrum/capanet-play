"""Turning the network's logits into a move, with the knobs a player can actually feel.

CapaNet is searchless: it scores every legal move once and plays one of them. There is no
depth, no time control and nothing to think about -- so the only things worth exposing are
*which* of the scored moves it is allowed to pick, and how much it is allowed to prefer
the best one.

Four knobs, and they interact in a way worth being precise about:

  min_p        a probability floor *relative to the best move*: a move is a candidate
               only if it carries at least this fraction of the top move's probability.
  epsilon      an *absolute* probability floor: never consider a move the model rates
               below this, however flat the position.
  top_k        an upper bound on how many ranked moves are candidates. 0 means no cap.
  temperature  how sharply it prefers the better candidates. Applied as p^(1/T) on the
               already-normalised probabilities, so T < 1 sharpens towards the top move
               and T > 1 flattens towards picking uniformly among the candidates.

The two floors bound *different* failure modes, which is why both are set:

  * In a **peaked** position -- save the queen at 95% -- `min_p` collapses the candidate
    set to the single move. An absolute floor cannot do this: 0.15 would happily keep a
    distinct second move at 16%.
  * In a **flat** position, `min_p` scales down with the top move and widens. Measured on
    this checkpoint, the flattest positions have p_max around 0.14, where a 0.5x relative
    floor drops to 0.07 and admits up to six moves -- every one of which the model rates
    as weak in absolute terms. `epsilon` is what refuses those, and `top_k` caps the
    count as a backstop.

So the candidate cut is `max(epsilon, min_p * p_max)`, then `top_k`. Together they cost
almost nothing: on 440 positions from self-play the triple bound averages 1.36
candidates against 1.75 for the relative floor alone, plays the top move in 67.7% of
positions against 47.0%, and raises the weakest move it will ever choose over its best
from 8.8% to 20.1%.

The absolute floor is set at 0.20 because that is where it stops being free. Sweeping it
over the same positions, game-level variety is *identical* -- 12 of 12 distinct self-play
games -- at every floor from 0.00 to 0.20, falls to 11 at 0.25 and collapses to 7 at
0.30. So everything below 0.20 is paying in strength for variety that was already there,
and the one real tradeoff sits above it.

### Why min_p and not just top_k

`top_k` cuts by *rank*, which is the wrong cut. `top_k=2` samples the runner-up whatever
its probability is -- at 45% and at 0.4%, identically. So in a position where one move is
forced (save the queen at 95%, everything else junk) it plays the junk 5% of the time,
and over 20 own moves that is a 78% chance of at least one howler per game. Measured on
an early checkpoint, `top_k=2` at T=1.0 cost 110 Elo, and this is the mechanism.

A relative floor instead makes the candidate set follow the *shape* of the distribution:
it collapses to a single move where the model is sure and widens where the model sees a
real choice. That is the behaviour `varied` wants, and it is why that preset sets a floor
rather than a count.

The honest limit: the probability is the model's confidence about which move is best, not
an estimate of how bad the alternatives are. A floor bounds how far down its own ranking
the engine will go; it cannot tell "second-best by a hair" from "drops a piece". So
`varied` is genuinely weaker than `best`, just far less weak than a top-k of the same
breadth.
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
    name: str          # stable machine key, used by the HTTP API
    label: str         # what the player sees
    top_k: int
    temperature: float
    blurb: str
    min_p: float = 0.0
    epsilon: float = 0.0

    def knobs(self) -> str:
        """The settings, for display. Says what is actually doing the work."""
        if self.min_p <= 0.0 and self.epsilon <= 0.0 and self.top_k == 1:
            return "argmax"
        parts = []
        if self.min_p > 0.0:
            parts.append(f"≥ {self.min_p:g}× best")
        if self.epsilon > 0.0:
            parts.append(f"≥ {self.epsilon:.0%}")
        if self.top_k > 1:
            parts.append(f"max {self.top_k}")
        if self.temperature != 1.0:
            parts.append(f"T {self.temperature:g}")
        return ", ".join(parts)


# Three presets. The numbers in the blurbs are measured on this checkpoint, not guessed
# -- see the note on each. Centipawn costs are still absent: they need a Stockfish-
# annotated position set, and a guessed number there would be worse than none.
PRESETS: tuple[Preset, ...] = (
    Preset(
        "best",
        "Best move",
        top_k=1,
        temperature=1.0,
        blurb="Always its top-ranked move. Strongest, and the same every time -- replay "
        "the same position and you get the same move, so it plays one game per opening.",
    ),
    Preset(
        "varied",
        "Varied",
        top_k=3,
        temperature=1.0,
        min_p=0.5,
        epsilon=0.20,
        blurb="Considers up to three moves, each at least half as likely as its best and "
        "never below 20% on its own. Where it is sure, that is one move and it plays its "
        "best anyway; where the position is genuinely open, it chooses. Every game "
        "different, and it still plays its top move in about 68% of positions.",
    ),
    Preset(
        "careless",
        "Careless",
        top_k=6,
        temperature=1.6,
        min_p=0.05,
        epsilon=0.03,
        blurb="Picks almost evenly among up to six moves. Noticeably weaker and prone to "
        "real mistakes -- the setting to beat it with, or to see what it nearly played. "
        "The 3% absolute floor still stops it reaching moves it considers hopeless, so "
        "it is careless rather than random.",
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

    def candidates(self, ranked: list, preset: Preset) -> list:
        """The moves this preset may pick from, best first.

        Both cuts apply to the model's own probabilities, before temperature reshapes
        the survivors -- so "at least half the best move" means half as the model
        reported it, not half of something a temperature has already distorted.

        `top_k` of 0 *or 1* means no cap here. 1 is the argmax default rather than a
        deliberate request for one candidate, and reading it as a cap would make a
        floor-only preset silently collapse to argmax.
        """
        out = ranked if preset.top_k <= 1 else ranked[: preset.top_k]
        # Narrowest floor wins: the relative one bounds the peaked case, the absolute one
        # bounds the flat case where the relative floor has scaled itself down.
        floor = max(preset.epsilon, preset.min_p * ranked[0][1])
        if floor > 0.0:
            # The top move always survives: a floor above p_max must degrade to argmax,
            # not to an empty candidate set.
            out = [pair for pair in out if pair[1] >= floor] or [ranked[0]]
        return out

    def choose(self, board: chess.Board, preset: Preset) -> tuple[chess.Move, list]:
        ranked = self.rank(board)
        if not ranked:
            raise ValueError("no legal moves")
        sampling = (
            preset.top_k != 1 or preset.min_p > 0.0 or preset.epsilon > 0.0
        ) and preset.temperature > 0.0
        if not sampling:
            return ranked[0][0], ranked

        candidates = self.candidates(ranked, preset)
        if len(candidates) == 1:
            return ranked[0][0], ranked
        weights = np.array([p for _, p in candidates], dtype=np.float64)
        weights = np.power(np.clip(weights, 1e-12, None), 1.0 / preset.temperature)
        total = weights.sum()
        if not np.isfinite(total) or total <= 0.0:
            return ranked[0][0], ranked
        pick = int(self.rng.choice(len(candidates), p=weights / total))
        return candidates[pick][0], ranked
