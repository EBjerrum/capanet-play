"""Tests for the player app.

The first one matters more than all the others. This app reimplements CapaNet's forward
pass in numpy and carries a copied featuriser, and neither reimplementation fails loudly
when it is wrong -- it just ranks moves slightly differently, which reads as a weak model
rather than a bug. The golden check is the only thing standing between those two
explanations.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import chess
import pytest

from capanet_play.net import CapaNet, bundle_dir
from capanet_play.player import PRESETS, PRESETS_BY_NAME, Player
from capanet_play.server import build, serve
from capanet_play.verify import GoldenMismatch, verify_golden


@pytest.fixture(scope="module")
def net():
    return CapaNet.load(bundle_dir())


@pytest.fixture(scope="module")
def player(net):
    return Player(net, seed=0)


def test_numpy_forward_matches_pytorch(net, player):
    """Every golden position, to the exported reference logits."""
    result = verify_golden(net, player.features)
    assert result["checked"] == 64
    assert result["worst_delta"] < result["tolerance"]


def test_golden_check_catches_a_broken_forward_pass(net, player):
    """A guard that cannot fail is not a guard. Break the weights; it must notice."""
    original = net.w["gather_head.mlp.5.bias"].copy()
    try:
        net.w["gather_head.mlp.5.bias"] = original + 1.0
        # A constant shift on the final bias moves every logit equally, which leaves the
        # *ranking* untouched -- exactly the kind of error that would never show up in
        # play, and the check still has to see it.
        with pytest.raises(GoldenMismatch):
            verify_golden(net, player.features)
    finally:
        net.w["gather_head.mlp.5.bias"] = original
    assert verify_golden(net, player.features)["checked"] == 64


def test_golden_check_catches_a_drifted_featuriser(net, player):
    """If the move list disagrees, say so plainly rather than comparing logits."""

    def wrong(fen):
        planes, scalars, feats, ucis, fs, ts = player.features(fen)
        return planes, scalars, feats, list(reversed(ucis)), fs, ts

    with pytest.raises(GoldenMismatch, match="move generation disagrees"):
        verify_golden(net, wrong)


def test_ranking_is_a_distribution_over_every_legal_move(player):
    board = chess.Board()
    ranked = player.rank(board)
    assert len(ranked) == board.legal_moves.count() == 20
    assert {m.uci() for m, _ in ranked} == {m.uci() for m in board.legal_moves}
    assert sum(p for _, p in ranked) == pytest.approx(1.0, abs=1e-5)
    # Sorted best first, which the UI relies on.
    assert all(a[1] >= b[1] for a, b in zip(ranked, ranked[1:], strict=False))


def test_default_preset_is_deterministic(net):
    """Two players, two seeds, same move: argmax must not depend on the RNG at all."""
    board = chess.Board()
    a = Player(net, seed=1).choose(board, PRESETS_BY_NAME["default"])[0]
    b = Player(net, seed=99).choose(board, PRESETS_BY_NAME["default"])[0]
    assert a == b
    assert a == Player(net, seed=1).rank(board)[0][0]


def test_sampling_presets_stay_inside_their_top_k(net):
    """`careless` should vary, but never reach outside the candidates it was given."""
    board = chess.Board()
    player = Player(net, seed=7)
    preset = PRESETS_BY_NAME["careless"]
    allowed = {m.uci() for m, _ in player.rank(board)[: preset.top_k]}
    picked = {player.choose(board, preset)[0].uci() for _ in range(40)}
    assert picked <= allowed
    # And it must actually sample, otherwise the preset does nothing.
    assert len(picked) > 1


def test_every_preset_plays_a_legal_move(net):
    player = Player(net, seed=3)
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    for preset in PRESETS:
        move, ranked = player.choose(board, preset)
        assert move in board.legal_moves
        assert len(ranked) == board.legal_moves.count()


def test_a_position_with_one_legal_move_is_forced(net):
    player = Player(net, seed=0)
    board = chess.Board("7k/8/8/8/8/8/5KQ1/8 b - - 0 1")
    assert board.legal_moves.count() == 1
    for preset in PRESETS:
        assert player.choose(board, preset)[0] == next(iter(board.legal_moves))


def test_build_verifies_and_reports_what_it_loaded():
    game, info = build(seed=0)
    assert info["verified"] == 64
    assert info["params"] == 169985
    assert len(info["weights"]) == 12
    assert game.board == chess.Board()


class _Client:
    def __init__(self, url: str) -> None:
        self.base, _, token = url.partition("/?t=")
        self.token = token

    def __call__(self, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(
            self.base + path,
            method="GET" if body is None else "POST",
            headers={"X-CapaNet-Token": self.token, "Content-Type": "application/json"},
            data=None if body is None else json.dumps(body).encode(),
        )
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read())


@pytest.fixture
def client():
    httpd, url = serve(port=0, seed=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield _Client(url), httpd
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_playing_a_move_gets_a_reply(client):
    call, _ = client
    state = call("/state")
    assert state["turn"] == "white" and len(state["legal"]) == 20

    state = call("/move", {"uci": "e2e4"})
    assert len(state["history"]) == 2, "the engine should have replied"
    assert state["humanToMove"] is True
    assert state["ranking"], "the engine's own ranking should be reported"
    assert state["ranking"][0]["p"] >= state["ranking"][-1]["p"]


def test_illegal_move_is_refused_without_touching_the_game(client):
    call, _ = client
    call("/move", {"uci": "e2e4"})
    before = call("/state")["history"]
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        call("/move", {"uci": "e1e8"})
    assert excinfo.value.code == 400
    assert call("/state")["history"] == before


def test_playing_black_lets_the_engine_open(client):
    call, _ = client
    state = call("/new", {"humanIsWhite": False})
    assert len(state["history"]) == 1, "the engine should have opened"
    assert state["humanIsWhite"] is False
    assert state["humanToMove"] is True
    assert state["turn"] == "black"
    # And a legal black reply goes through, giving two more plies.
    state = call("/move", {"uci": state["legal"][0]})
    assert len(state["history"]) == 3


def test_a_move_that_is_not_a_move_is_refused(client):
    call, _ = client
    for bad in ("", "e2", "zz9z9z", "e2e4e4"):
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            call("/move", {"uci": bad})
        assert excinfo.value.code == 400
    assert call("/state")["history"] == []


def test_undo_returns_the_same_decision(client):
    call, _ = client
    call("/move", {"uci": "e2e4"})
    state = call("/undo", {})
    assert state["history"] == []
    assert state["humanToMove"] is True


def test_requests_without_the_token_are_refused(client):
    _, httpd = client
    url = f"http://127.0.0.1:{httpd.server_port}/state"
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        urllib.request.urlopen(urllib.request.Request(url))
    assert excinfo.value.code == 403


def test_the_page_carries_no_unfilled_placeholders(client):
    _, httpd = client
    url = f"http://127.0.0.1:{httpd.server_port}/"
    with urllib.request.urlopen(url) as response:
        html = response.read().decode()
    for placeholder in ("__TOKEN__", "__PIECES__", "__INFO__", "__PRESETS__"):
        assert placeholder not in html
    # The 12 piece glyphs must have travelled, or the board renders empty.
    assert html.count("<g id=") >= 12


def test_unknown_preset_is_refused(client):
    call, _ = client
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        call("/preset", {"preset": "grandmaster"})
    assert excinfo.value.code == 400
