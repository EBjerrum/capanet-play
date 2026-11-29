"""Board featurisation, organised into switchable feature groups.

The idea
--------
Give the network *geometry*, not judgement.  A bishop controlling a square from across the
board is a fact that python-chess can compute exactly; making the network rediscover it
from 12 piece planes costs parameters and training data for no reason.  So for every
square we present who attacks it and who defends it, broken down by piece type -- and then
we let the network decide what a pawn attacker is worth relative to a rook attacker.

What we deliberately do *not* bake in is valuation.  "A pawn is worth 1 and a queen 9",
"this piece is hanging", "this exchange loses material" are all heuristics, and hard-coding
them would be handing the network our own mediocre chess understanding as ground truth.
Those features exist (the `heuristics` group) precisely so the experiment can be run, but
they are off by default.  With deep enough networks and enough games none of this is
necessary; the point here is a lean, fast engine that gets a lot from a little.

Featurisation costs a few milliseconds per position, which is negligible against the
network itself -- so the representation is chosen for informativeness, not for speed.

Orientation: everything is from the point of view of the side to move ("us" / "them"),
and the board is mirrored vertically when black is to move, so the network only ever has
to learn one side of the game.  See docs/FEATURES.md for the human-language tour.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import chess
import numpy as np

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
PROMOTION_TYPES = [None, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
PIECE_NAMES = [chess.piece_name(pt) for pt in PIECE_TYPES]

# Only the `heuristics` feature group and the baseline players use these.  They are
# deliberately kept out of the default featurisation -- see the module docstring.
PIECE_VALUE: dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.25,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 20.0,
}
MAX_VALUE = 20.0

# Attack counts are divided by this before being fed in; two attackers of one type on one
# square is common, more than that is rare.
ATTACK_SCALE = 2.0


# ---------------------------------------------------------------------------
# feature group layout
# ---------------------------------------------------------------------------
# The full tensors always have the same layout and a FeatureConfig selects a subset of
# indices from it, so an ablation can never silently permute features relative to a model
# trained under a different config.

PLANE_GROUPS: dict[str, list[str]] = {
    # The naive baseline: just what is where.
    "pieces": [
        *[f"us_{name}" for name in PIECE_NAMES],
        *[f"them_{name}" for name in PIECE_NAMES],
    ],
    # The core of the idea: raw attack and defence geometry, per attacking piece type.
    # "Our attackers of a square" is its defender count when we occupy it, so these 12
    # planes carry threats and defences at once, for every square -- including the empty
    # ones, which are exactly the squares we might move to.
    "attackers": [
        *[f"us_{name}_attacks" for name in PIECE_NAMES],
        *[f"them_{name}_attacks" for name in PIECE_NAMES],
    ],
    # Legal constraints that attack maps do not express.
    "structure": [
        "us_pinned",
        "them_pinned",
    ],
    # Rules state that is not inferable from piece placement.
    "meta": [
        "en_passant",
        "white_to_move",
        "us_castling",
        "them_castling",
    ],
    # Hand-coded valuation, off by default.  Everything here is derived from the planes
    # above plus our own piece values -- which is exactly why it is opt-in.
    "heuristics": [
        "us_attack_count",
        "them_attack_count",
        "us_cheapest_attacker",
        "them_cheapest_attacker",
        "us_strongest_attacker",
        "them_strongest_attacker",
        "occupant_value_signed",
        "us_value_at_risk",
        "them_value_at_risk",
    ],
}

SCALAR_GROUPS: dict[str, list[str]] = {
    "basic": [
        "in_check",
        "us_castle_k",
        "us_castle_q",
        "them_castle_k",
        "them_castle_q",
        "halfmove_clock",
        "fullmove_number",
        "n_legal_moves",
    ],
    # Raw material census -- counts, not values.  The network can weigh them itself.
    "counts": [
        *[f"us_n_{name}" for name in PIECE_NAMES],
        *[f"them_n_{name}" for name in PIECE_NAMES],
    ],
    "heuristics": [
        "material_balance",
        "us_attacked_squares",
        "them_attacked_squares",
        "us_total_at_risk",
        "them_total_at_risk",
        "us_n_hanging",
        "them_n_hanging",
    ],
}

PLANE_NAMES: list[str] = [name for names in PLANE_GROUPS.values() for name in names]
SCALAR_NAMES: list[str] = [name for names in SCALAR_GROUPS.values() for name in names]
PLANE_INDEX: dict[str, int] = {name: i for i, name in enumerate(PLANE_NAMES)}
SCALAR_INDEX: dict[str, int] = {name: i for i, name in enumerate(SCALAR_NAMES)}
N_PLANES_FULL = len(PLANE_NAMES)
N_SCALARS_FULL = len(SCALAR_NAMES)


def _indices(groups: dict[str, list[str]], index: dict[str, int], enabled: set[str]) -> np.ndarray:
    return np.array(
        [index[name] for group, names in groups.items() if group in enabled for name in names],
        dtype=np.int64,
    )


@dataclass(frozen=True)
class FeatureConfig:
    """Which feature groups to feed the network.

    Defaults are the geometric featurisation: raw attack and defence maps, no valuation.
    ``FeatureConfig.naive()`` is pieces and positions only -- the baseline the attack maps
    are measured against.  ``heuristics=True`` adds the hand-coded value layer on top, so
    "do our piece values help, given the geometry?" is a measurable question.
    """

    # --- board feature groups ---
    attackers: bool = True
    structure: bool = True
    counts: bool = True
    # --- move feature groups ---
    move_context: bool = True
    lookahead: bool = True
    # Count the opponent's legal replies after each candidate move.  Informative but costs
    # a full move generation per candidate; off by default for bulk training.
    opponent_mobility: bool = False
    # --- hand-coded valuation (piece values, SEE, value-at-risk) ---
    heuristics: bool = False
    # Finer-grained overrides of `heuristics`, None meaning "follow it".  These separate
    # two different reasons the valuation group might help: the summary *planes*
    # (cheapest/strongest attacker, value-at-risk) are strictly *less* informative than
    # the 12 raw attacker planes they are derived from, so if they help it is because a
    # pre-computed min-over-piece-types is easier to use than one the network must learn.
    # The *move* features contain SEE, a recursive exchange resolution that no static
    # attack map can express at all. Opposite conclusions follow, so they need separating.
    heuristic_planes: bool | None = None
    heuristic_moves: bool | None = None

    @property
    def use_heuristic_planes(self) -> bool:
        return self.heuristics if self.heuristic_planes is None else self.heuristic_planes

    @property
    def use_heuristic_moves(self) -> bool:
        return self.heuristics if self.heuristic_moves is None else self.heuristic_moves

    @classmethod
    def naive(cls) -> FeatureConfig:
        """Piece placement plus move from/to only -- the notebook-style baseline."""
        return cls(
            attackers=False,
            structure=False,
            counts=False,
            move_context=False,
            lookahead=False,
            opponent_mobility=False,
            heuristics=False,
        )

    @cached_property
    def enabled_plane_groups(self) -> set[str]:
        groups = {"pieces", "meta"}
        for flag, name in ((self.attackers, "attackers"), (self.structure, "structure"),
                           (self.use_heuristic_planes, "heuristics")):
            if flag:
                groups.add(name)
        return groups

    @cached_property
    def enabled_scalar_groups(self) -> set[str]:
        groups = {"basic"}
        if self.counts:
            groups.add("counts")
        if self.use_heuristic_planes:
            groups.add("heuristics")
        return groups

    @cached_property
    def plane_indices(self) -> np.ndarray:
        return _indices(PLANE_GROUPS, PLANE_INDEX, self.enabled_plane_groups)

    @cached_property
    def scalar_indices(self) -> np.ndarray:
        return _indices(SCALAR_GROUPS, SCALAR_INDEX, self.enabled_scalar_groups)

    @property
    def needs_attack_maps(self) -> bool:
        """Whether the attack-map scan has to run at all."""
        return (
            self.attackers
            or self.use_heuristic_planes
            or self.use_heuristic_moves
            or self.move_context
        )

    @property
    def n_planes(self) -> int:
        return len(self.plane_indices)

    @property
    def n_scalars(self) -> int:
        return len(self.scalar_indices)

    @property
    def plane_names(self) -> list[str]:
        return [PLANE_NAMES[i] for i in self.plane_indices]

    @property
    def scalar_names(self) -> list[str]:
        return [SCALAR_NAMES[i] for i in self.scalar_indices]

    def to_dict(self) -> dict[str, bool]:
        return {
            "attackers": self.attackers,
            "structure": self.structure,
            "counts": self.counts,
            "move_context": self.move_context,
            "lookahead": self.lookahead,
            "opponent_mobility": self.opponent_mobility,
            "heuristics": self.heuristics,
            "heuristic_planes": self.heuristic_planes,
            "heuristic_moves": self.heuristic_moves,
        }


# ---------------------------------------------------------------------------
# attack / defence maps
# ---------------------------------------------------------------------------


class ThreatMap:
    """Who attacks and defends every square, broken down by attacking piece type.

    Built from one ``board.attacks()`` call per piece -- at most 32 -- and then everything
    else (attacker counts, cheapest attacker, material at risk) is derived from the same
    array.  Computed once per position and shared by every candidate move, which is what
    makes scoring ~30 moves per position cheap.
    """

    __slots__ = ("board", "us", "them", "flip", "computed", "attacks", "occupant", "owner")

    def __init__(self, board: chess.Board, compute_attacks: bool = True) -> None:
        self.board = board
        self.us = board.turn
        self.them = not board.turn
        self.flip = board.turn == chess.BLACK
        self.computed = compute_attacks

        # attacks[1 = ours / 0 = theirs][piece type index][square] = number of attackers.
        self.attacks = np.zeros((2, 6, 64), dtype=np.float32)
        # Piece type index of the occupant of each square, -1 if empty.
        self.occupant = np.full(64, -1, dtype=np.int8)
        # 1 = ours, 0 = theirs, -1 = empty.
        self.owner = np.full(64, -1, dtype=np.int8)

        for square, piece in board.piece_map().items():
            type_index = PIECE_TYPES.index(piece.piece_type)
            self.occupant[square] = type_index
            is_ours = 1 if piece.color == self.us else 0
            self.owner[square] = is_ours
            if compute_attacks:
                for target in board.attacks(square):
                    self.attacks[is_ours, type_index, target] += 1.0

    # --- raw geometry -------------------------------------------------------

    def attacker_counts(self, square: int, *, by_us: bool) -> np.ndarray:
        """(6,) counts of attackers of `square`, indexed by PIECE_TYPES."""
        return self.attacks[1 if by_us else 0, :, square]

    def n_attackers(self, square: int, *, by_us: bool) -> float:
        return float(self.attacks[1 if by_us else 0, :, square].sum())

    # --- derived valuation (only used by the `heuristics` group) -------------

    def cheapest_attacker(self, square: int, *, by_us: bool) -> float:
        counts = self.attacker_counts(square, by_us=by_us)
        present = np.nonzero(counts)[0]
        return float(min(PIECE_VALUE[PIECE_TYPES[i]] for i in present)) if present.size else 0.0

    def strongest_attacker(self, square: int, *, by_us: bool) -> float:
        counts = self.attacker_counts(square, by_us=by_us)
        present = np.nonzero(counts)[0]
        return float(max(PIECE_VALUE[PIECE_TYPES[i]] for i in present)) if present.size else 0.0

    def occupant_value(self, square: int) -> float:
        type_index = self.occupant[square]
        return 0.0 if type_index < 0 else PIECE_VALUE[PIECE_TYPES[type_index]]

    def value_at_risk(self, square: int) -> float:
        """Material on `square` that is plausibly winnable by its attackers.

        A heuristic, and labelled as one: non-zero when the occupant is attacked and
        either undefended, or attacked by something strictly cheaper than itself.  Catches
        hanging pieces and the queen-meets-pawn case; blind to pins, overloaded defenders
        and discovered attacks.
        """
        owner = self.owner[square]
        if owner < 0:
            return 0.0
        occupant = self.occupant_value(square)
        defender_is_us = owner == 1
        if self.n_attackers(square, by_us=not defender_is_us) == 0:
            return 0.0
        if self.n_attackers(square, by_us=defender_is_us) == 0:
            return occupant
        cheapest = self.cheapest_attacker(square, by_us=not defender_is_us)
        return max(0.0, occupant - cheapest)


# ---------------------------------------------------------------------------
# board features
# ---------------------------------------------------------------------------


def _orient(square: int, flip: bool) -> int:
    return chess.square_mirror(square) if flip else square


def _orient_all(values: np.ndarray, flip: bool) -> np.ndarray:
    """Mirror a (..., 64) array vertically when black is to move."""
    if not flip:
        return values
    return values.reshape(*values.shape[:-1], 8, 8)[..., ::-1, :].reshape(values.shape)


def board_planes(
    board: chess.Board,
    threats: ThreatMap,
    config: FeatureConfig | None = None,
) -> np.ndarray:
    """Return the (config.n_planes, 8, 8) board feature stack, side-to-move oriented."""
    config = config or FeatureConfig()
    flip = threats.flip
    us, them = threats.us, threats.them
    planes = np.zeros((N_PLANES_FULL, 64), dtype=np.float32)
    p = PLANE_INDEX

    for square, piece in board.piece_map().items():
        prefix = "us" if piece.color == us else "them"
        planes[p[f"{prefix}_{chess.piece_name(piece.piece_type)}"], _orient(square, flip)] = 1.0

    if config.attackers:
        for side_index, prefix in ((1, "us"), (0, "them")):
            for type_index, name in enumerate(PIECE_NAMES):
                planes[p[f"{prefix}_{name}_attacks"]] = _orient_all(
                    threats.attacks[side_index, type_index] / ATTACK_SCALE, flip
                )

    if config.structure:
        # Only occupied squares can be pinned, so walk the piece map rather than all 64
        # squares -- is_pinned() is not cheap and this cuts the calls by about 4x.
        for square, piece in board.piece_map().items():
            key = "us_pinned" if piece.color == us else "them_pinned"
            if board.is_pinned(piece.color, square):
                planes[p[key], _orient(square, flip)] = 1.0

    if config.heuristics:
        for square in chess.SQUARES:
            sq = _orient(square, flip)
            planes[p["us_attack_count"], sq] = threats.n_attackers(square, by_us=True) / 3.0
            planes[p["them_attack_count"], sq] = threats.n_attackers(square, by_us=False) / 3.0
            planes[p["us_cheapest_attacker"], sq] = (
                threats.cheapest_attacker(square, by_us=True) / MAX_VALUE
            )
            planes[p["them_cheapest_attacker"], sq] = (
                threats.cheapest_attacker(square, by_us=False) / MAX_VALUE
            )
            planes[p["us_strongest_attacker"], sq] = (
                threats.strongest_attacker(square, by_us=True) / MAX_VALUE
            )
            planes[p["them_strongest_attacker"], sq] = (
                threats.strongest_attacker(square, by_us=False) / MAX_VALUE
            )
            owner = threats.owner[square]
            if owner >= 0:
                signed = threats.occupant_value(square) / 9.0
                planes[p["occupant_value_signed"], sq] = signed if owner == 1 else -signed
                key = "us_value_at_risk" if owner == 1 else "them_value_at_risk"
                planes[p[key], sq] = threats.value_at_risk(square) / 9.0

    if board.ep_square is not None:
        planes[p["en_passant"], _orient(board.ep_square, flip)] = 1.0
    if board.turn == chess.WHITE:
        planes[p["white_to_move"], :] = 1.0
    for colour, key in ((us, "us_castling"), (them, "them_castling")):
        if board.has_kingside_castling_rights(colour):
            square = chess.H1 if colour == chess.WHITE else chess.H8
            planes[p[key], _orient(square, flip)] = 1.0
        if board.has_queenside_castling_rights(colour):
            square = chess.A1 if colour == chess.WHITE else chess.A8
            planes[p[key], _orient(square, flip)] = 1.0

    return planes[config.plane_indices].reshape(config.n_planes, 8, 8)


def board_scalars(
    board: chess.Board,
    threats: ThreatMap,
    config: FeatureConfig | None = None,
    n_legal: int | None = None,
) -> np.ndarray:
    """Return the (config.n_scalars,) vector of whole-position features."""
    config = config or FeatureConfig()
    us, them = threats.us, threats.them
    scalars = np.zeros(N_SCALARS_FULL, dtype=np.float32)
    s = SCALAR_INDEX
    if n_legal is None:
        n_legal = board.legal_moves.count()

    scalars[s["in_check"]] = float(board.is_check())
    scalars[s["us_castle_k"]] = float(board.has_kingside_castling_rights(us))
    scalars[s["us_castle_q"]] = float(board.has_queenside_castling_rights(us))
    scalars[s["them_castle_k"]] = float(board.has_kingside_castling_rights(them))
    scalars[s["them_castle_q"]] = float(board.has_queenside_castling_rights(them))
    scalars[s["halfmove_clock"]] = board.halfmove_clock / 50.0
    scalars[s["fullmove_number"]] = board.fullmove_number / 100.0
    scalars[s["n_legal_moves"]] = n_legal / 40.0

    if config.counts:
        for piece_type, name in zip(PIECE_TYPES, PIECE_NAMES, strict=True):
            scalars[s[f"us_n_{name}"]] = len(board.pieces(piece_type, us)) / 8.0
            scalars[s[f"them_n_{name}"]] = len(board.pieces(piece_type, them)) / 8.0

    if config.use_heuristic_planes:
        us_material = sum(PIECE_VALUE[pt] * len(board.pieces(pt, us)) for pt in PIECE_TYPES[:-1])
        them_material = sum(
            PIECE_VALUE[pt] * len(board.pieces(pt, them)) for pt in PIECE_TYPES[:-1]
        )
        us_risk = them_risk = 0.0
        us_hanging = them_hanging = 0
        for square in chess.SQUARES:
            risk = threats.value_at_risk(square)
            if risk <= 0.0:
                continue
            if threats.owner[square] == 1:
                us_risk += risk
                us_hanging += 1
            else:
                them_risk += risk
                them_hanging += 1

        covered = threats.attacks.sum(axis=1) > 0
        scalars[s["material_balance"]] = (us_material - them_material) / 39.0
        scalars[s["us_attacked_squares"]] = float(covered[1].sum()) / 64.0
        scalars[s["them_attacked_squares"]] = float(covered[0].sum()) / 64.0
        scalars[s["us_total_at_risk"]] = us_risk / 9.0
        scalars[s["them_total_at_risk"]] = them_risk / 9.0
        scalars[s["us_n_hanging"]] = us_hanging / 8.0
        scalars[s["them_n_hanging"]] = them_hanging / 8.0

    return scalars[config.scalar_indices]
