"""Candidate-move featurisation, in the same switchable groups as features.py.

A position's ThreatMap is computed once and shared across all of its legal moves, so the
per-move cost stays low.

As with the board features, the default is geometry: for a candidate move we present who
attacks and defends the square it leaves and the square it lands on, broken down by piece
type.  Whether landing next to a pawn is bad is then the network's conclusion, not our
assumption.  The valuation features -- piece values and static exchange evaluation -- live
in the opt-in `heuristics` group so their contribution can be measured rather than assumed.
"""

from __future__ import annotations

import chess
import numpy as np

from .features import (
    ATTACK_SCALE,
    MAX_VALUE,
    PIECE_NAMES,
    PIECE_VALUE,
    PROMOTION_TYPES,
    FeatureConfig,
    ThreatMap,
)

MOVE_GROUPS: dict[str, list[str]] = {
    # Everything derivable from "which piece goes where" -- the naive baseline, and
    # roughly what the inspiration notebook feeds its model.
    "basic": [
        *[f"from_{name}" for name in chess.SQUARE_NAMES],
        *[f"to_{name}" for name in chess.SQUARE_NAMES],
        *[f"piece_{name}" for name in PIECE_NAMES],
        *[f"promote_{'none' if pt is None else chess.piece_name(pt)}" for pt in PROMOTION_TYPES],
        *[f"captures_{name}" for name in ["nothing", *PIECE_NAMES]],
        "is_en_passant",
        "is_castling",
        "to_rank",
        "to_centre_distance",
        "to_dist_enemy_king",
    ],
    # Raw attack/defence geometry of the two squares the move involves.  This is what lets
    # the network see "a bishop on the far side of the board covers where I'm going"
    # without having to derive it from piece planes and offsets.
    "context": [
        *[f"to_them_{name}_attacks" for name in PIECE_NAMES],
        *[f"to_us_{name}_attacks" for name in PIECE_NAMES],
        *[f"from_them_{name}_attacks" for name in PIECE_NAMES],
        *[f"from_us_{name}_attacks" for name in PIECE_NAMES],
    ],
    # One ply of look-ahead, without any search.  These are facts about the resulting
    # position, not valuations of it.
    "lookahead": [
        "gives_check",
        "is_checkmate",
        "is_stalemate",
        "mobility_from_destination",
    ],
    "opponent_mobility": [
        "opponent_reply_count",
    ],
    # Hand-coded valuation, off by default.
    "heuristics": [
        "see",
        "see_is_losing",
        "moving_piece_value",
        "captured_value",
        "to_them_cheapest",
        "to_us_cheapest",
        "to_square_risk",
        "from_square_risk",
    ],
}

MOVE_FEATURE_NAMES: list[str] = [name for names in MOVE_GROUPS.values() for name in names]
MOVE_INDEX: dict[str, int] = {name: i for i, name in enumerate(MOVE_FEATURE_NAMES)}
N_MOVE_FEATURES_FULL = len(MOVE_FEATURE_NAMES)

_CENTRE_DISTANCE = np.array(
    [
        max(abs(chess.square_file(sq) - 3.5), abs(chess.square_rank(sq) - 3.5))
        for sq in chess.SQUARES
    ],
    dtype=np.float32,
)


def enabled_move_groups(config: FeatureConfig) -> set[str]:
    groups = {"basic"}
    for flag, name in (
        (config.move_context, "context"),
        (config.lookahead, "lookahead"),
        (config.opponent_mobility, "opponent_mobility"),
        (config.use_heuristic_moves, "heuristics"),
    ):
        if flag:
            groups.add(name)
    return groups


def move_indices(config: FeatureConfig) -> np.ndarray:
    enabled = enabled_move_groups(config)
    return np.array(
        [
            MOVE_INDEX[name]
            for group, names in MOVE_GROUPS.items()
            if group in enabled
            for name in names
        ],
        dtype=np.int64,
    )


def n_move_features(config: FeatureConfig) -> int:
    return len(move_indices(config))


def move_feature_names(config: FeatureConfig) -> list[str]:
    return [MOVE_FEATURE_NAMES[i] for i in move_indices(config)]


# ---------------------------------------------------------------------------
# static exchange evaluation (heuristics group only)
# ---------------------------------------------------------------------------


def _recapture_gain(board: chess.Board, square: int) -> float:
    """Best material the side to move can win by continuing captures on `square`.

    Uses the standard least-valuable-attacker approximation and real push/pop, so x-ray
    attackers hiding behind a captured piece are revealed correctly.  Recapturing is
    optional, hence the clamp at zero.
    """
    occupant = board.piece_type_at(square)
    if occupant is None:
        return 0.0
    occupant_value = PIECE_VALUE[occupant]

    attackers = sorted(
        board.attackers(board.turn, square),
        key=lambda sq: PIECE_VALUE[board.piece_type_at(sq)],
    )
    for from_square in attackers:
        promotion = None
        if board.piece_type_at(from_square) == chess.PAWN and chess.square_rank(square) in (0, 7):
            promotion = chess.QUEEN
        move = chess.Move(from_square, square, promotion=promotion)
        if not board.is_legal(move):
            continue
        board.push(move)
        try:
            gain = occupant_value - _recapture_gain(board, square)
        finally:
            board.pop()
        return max(0.0, gain)
    return 0.0


def static_exchange_eval(board: chess.Board, move: chess.Move) -> float:
    """Material (in pawns) the mover nets from the exchange sequence on move.to_square.

    A one-move tactical oracle: a queen stepping onto a pawn-covered square scores about
    -9.  Note that this *is* a heuristic -- it depends entirely on our chosen piece values
    -- which is why it sits in the opt-in heuristics group rather than the default input.
    """
    if board.is_en_passant(move):
        captured_value = PIECE_VALUE[chess.PAWN]
    else:
        captured = board.piece_type_at(move.to_square)
        captured_value = PIECE_VALUE[captured] if captured is not None else 0.0
    if move.promotion is not None:
        captured_value += PIECE_VALUE[move.promotion] - PIECE_VALUE[chess.PAWN]

    board.push(move)
    try:
        return captured_value - _recapture_gain(board, move.to_square)
    finally:
        board.pop()


# ---------------------------------------------------------------------------
# move features
# ---------------------------------------------------------------------------


def move_features(
    board: chess.Board,
    move: chess.Move,
    threats: ThreatMap,
    config: FeatureConfig | None = None,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Return the feature vector for one candidate move.

    `indices` can be passed pre-computed (the dataset does this) to avoid rebuilding the
    selection array for every move.
    """
    config = config or FeatureConfig()
    indices = move_indices(config) if indices is None else indices
    flip = threats.flip
    feats = np.zeros(N_MOVE_FEATURES_FULL, dtype=np.float32)
    m = MOVE_INDEX

    from_sq = chess.square_mirror(move.from_square) if flip else move.from_square
    to_sq = chess.square_mirror(move.to_square) if flip else move.to_square
    feats[m[f"from_{chess.SQUARE_NAMES[from_sq]}"]] = 1.0
    feats[m[f"to_{chess.SQUARE_NAMES[to_sq]}"]] = 1.0

    piece_type = board.piece_type_at(move.from_square)
    feats[m[f"piece_{chess.piece_name(piece_type)}"]] = 1.0
    promo = "none" if move.promotion is None else chess.piece_name(move.promotion)
    feats[m[f"promote_{promo}"]] = 1.0

    is_ep = board.is_en_passant(move)
    captured = chess.PAWN if is_ep else board.piece_type_at(move.to_square)
    captured_name = "nothing" if captured is None else chess.piece_name(captured)
    feats[m[f"captures_{captured_name}"]] = 1.0

    enemy_king = board.king(threats.them)
    feats[m["is_en_passant"]] = float(is_ep)
    feats[m["is_castling"]] = float(board.is_castling(move))
    feats[m["to_rank"]] = chess.square_rank(to_sq) / 7.0
    feats[m["to_centre_distance"]] = _CENTRE_DISTANCE[to_sq] / 3.5
    feats[m["to_dist_enemy_king"]] = (
        chess.square_distance(move.to_square, enemy_king) / 7.0 if enemy_king is not None else 0.0
    )

    if config.move_context:
        for square, prefix in ((move.to_square, "to"), (move.from_square, "from")):
            for by_us, side in ((False, "them"), (True, "us")):
                counts = threats.attacker_counts(square, by_us=by_us)
                for type_index, name in enumerate(PIECE_NAMES):
                    feats[m[f"{prefix}_{side}_{name}_attacks"]] = (
                        counts[type_index] / ATTACK_SCALE
                    )

    if config.lookahead or config.opponent_mobility:
        board.push(move)
        try:
            in_check = board.is_check()
            if config.lookahead:
                feats[m["gives_check"]] = float(in_check)
                feats[m["is_checkmate"]] = float(board.is_checkmate()) if in_check else 0.0
                feats[m["is_stalemate"]] = 0.0 if in_check else float(board.is_stalemate())
                feats[m["mobility_from_destination"]] = len(board.attacks(move.to_square)) / 27.0
            if config.opponent_mobility:
                feats[m["opponent_reply_count"]] = board.legal_moves.count() / 40.0
        finally:
            board.pop()

    if config.use_heuristic_moves:
        piece_value = PIECE_VALUE[piece_type]
        captured_value = PIECE_VALUE[captured] if captured is not None else 0.0
        see = static_exchange_eval(board, move)
        them_cheapest = threats.cheapest_attacker(move.to_square, by_us=False)
        them_n = threats.n_attackers(move.to_square, by_us=False)
        us_n = threats.n_attackers(move.to_square, by_us=True)

        feats[m["see"]] = float(np.clip(see, -9.0, 9.0)) / 9.0
        feats[m["see_is_losing"]] = float(see < 0.0)
        feats[m["moving_piece_value"]] = piece_value / 9.0
        feats[m["captured_value"]] = captured_value / 9.0
        feats[m["to_them_cheapest"]] = them_cheapest / MAX_VALUE
        us_cheapest = threats.cheapest_attacker(move.to_square, by_us=True)
        feats[m["to_us_cheapest"]] = us_cheapest / MAX_VALUE
        # Material we expose by landing here, ignoring the capture itself.
        feats[m["to_square_risk"]] = (
            max(0.0, piece_value - them_cheapest) / 9.0
            if them_n > 0 and (us_n == 0 or them_cheapest < piece_value)
            else 0.0
        )
        # Is the piece currently under threat, i.e. is this move an escape?
        feats[m["from_square_risk"]] = threats.value_at_risk(move.from_square) / 9.0

    return feats[indices]
