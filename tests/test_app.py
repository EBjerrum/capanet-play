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
    # The final Linear's index moves with the checkpoint's dropout setting, so ask the
    # net which layer that is instead of naming one.
    key = f"gather_head.mlp.{net.mlp_layers[-1]}.bias"
    original = net.w[key].copy()
    try:
        net.w[key] = original + 1.0
        # A constant shift on the final bias moves every logit equally, which leaves the
        # *ranking* untouched -- exactly the kind of error that would never show up in
        # play, and the check still has to see it.
        with pytest.raises(GoldenMismatch):
            verify_golden(net, player.features)
    finally:
        net.w[key] = original
    assert verify_golden(net, player.features)["checked"] == 64


def test_loader_finds_the_mlp_whatever_the_dropout_setting_was(net):
    """The head's layer numbers move with `dropout`, and both schemes must load.

    v8-scale was trained with dropout, so `nn.Sequential` gave its three Linear layers
    indices 0/3/5; v12-continued set `dropout: 0.0`, the Dropout modules were not built,
    and the same three layers became 0/2/4. Identical shapes, identical parameter count,
    and the hardcoded loader rejected the new checkpoint outright. This pins the fix.
    """
    from capanet_play.net import CapaNet

    assert net.mlp_layers == [0, 2, 4]

    # The v8-scale numbering, rebuilt from this bundle's own tensors.
    old_style = {k: v for k, v in net.w.items() if not k.startswith("gather_head.mlp.")}
    for new, old in zip([0, 2, 4], [0, 3, 5], strict=True):
        for part in ("weight", "bias"):
            old_style[f"gather_head.mlp.{old}.{part}"] = net.w[f"gather_head.mlp.{new}.{part}"]
    assert CapaNet(old_style, net.meta).mlp_layers == [0, 3, 5]

    with pytest.raises(ValueError, match="gather_head.mlp"):
        CapaNet({k: v for k, v in net.w.items()
                 if not k.startswith("gather_head.mlp.")}, net.meta)


def test_report_fatal_writes_a_log_and_does_not_block_without_a_terminal(monkeypatch):
    """The .app path: no tty, so no prompt, and the message must survive somewhere."""
    import subprocess as sp

    from capanet_play import __main__ as entry

    calls = []
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(entry.sys.stderr, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(sp, "run", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(entry, "input", lambda *a: pytest.fail("must not block"),
                        raising=False)

    entry.report_fatal("it broke", "the long detail")
    assert entry.LOG.read_text().startswith("it broke")


def test_applescript_string_escapes_quotes_and_backslashes():
    """A path with a quote in it must not end the AppleScript literal early."""
    from capanet_play.__main__ import _applescript_string

    assert _applescript_string('a "b" c') == '"a \\"b\\" c"'
    assert _applescript_string("a\\b") == '"a\\\\b"'


def test_the_packaged_entry_point_starts_with_output_redirected(tmp_path):
    """The two bugs that broke the first real CI run, in one test.

    Neither was visible from `pytest` or from running the app in a terminal:

    * `packaging/entry.py` is what PyInstaller freezes, and the bootloader runs it as a
      top-level script. Pointing it at `capanet_play/__main__.py` instead made every
      build die on `attempted relative import with no known parent package`.
    * stdout is block-buffered when it is not a terminal, so with output redirected the
      startup lines sat in the buffer while the server ran forever. The log stayed empty
      and the app looked like it had failed to start.

    Running the real entry script with stdout on a file reproduces both without building
    anything, which is the difference between a minute and a CI round trip.
    """
    import subprocess
    import sys
    import time
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    log = tmp_path / "out.log"
    with log.open("w") as fh:
        proc = subprocess.Popen(
            [sys.executable, str(root / "packaging" / "entry.py"),
             "--no-browser", "--port", "0"],
            stdout=fh, stderr=subprocess.STDOUT, cwd=root,
        )
    try:
        for _ in range(200):
            if "running at" in log.read_text():
                break
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        assert "running at" in log.read_text(), (
            f"entry point produced nothing in 20 s (exit={proc.poll()}):\n"
            f"{log.read_text()}"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=10)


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


def test_best_preset_is_deterministic(net):
    """Two players, two seeds, same move: argmax must not depend on the RNG at all."""
    board = chess.Board()
    a = Player(net, seed=1).choose(board, PRESETS_BY_NAME["best"])[0]
    b = Player(net, seed=99).choose(board, PRESETS_BY_NAME["best"])[0]
    assert a == b
    assert a == Player(net, seed=1).rank(board)[0][0]


def test_varied_never_plays_a_move_the_model_rates_far_below_its_best(net):
    """The property `varied` exists for, and the one a top-k cannot provide.

    A `top_k` of the same breadth will play the runner-up whatever its probability is, so
    in a forced position it plays the junk. A relative floor cannot: every move it is
    willing to consider carries at least half the best move's probability.
    """
    board = chess.Board()
    player = Player(net, seed=3)
    preset = PRESETS_BY_NAME["varied"]
    ranked = player.rank(board)
    for _, prob in player.candidates(ranked, preset):
        assert prob >= preset.min_p * ranked[0][1]


def test_varied_collapses_to_argmax_when_one_move_dominates(net):
    """Where the model is sure, the floor must leave exactly one candidate."""
    player = Player(net, seed=0)
    preset = PRESETS_BY_NAME["varied"]
    # A synthetic ranking: the real board rarely gives a 95/5 split, and the rule under
    # test is arithmetic on the ranking, not a property of any one position.
    board = chess.Board()
    legal = list(board.legal_moves)[:4]
    ranked = list(zip(legal, [0.95, 0.03, 0.01, 0.01], strict=True))
    assert player.candidates(ranked, preset) == [ranked[0]]


def test_a_floor_above_the_top_move_degrades_to_argmax_not_an_empty_set(net):
    player = Player(net, seed=0)
    board = chess.Board()
    legal = list(board.legal_moves)[:3]
    ranked = list(zip(legal, [0.4, 0.35, 0.25], strict=True))
    from capanet_play.player import Preset

    impossible = Preset("x", "x", top_k=0, temperature=1.0, blurb="", min_p=1.5)
    assert player.candidates(ranked, impossible) == [ranked[0]]


def test_sampling_presets_stay_inside_their_candidates(net):
    """`careless` should vary, but never reach outside the candidates it was given."""
    board = chess.Board()
    player = Player(net, seed=7)
    preset = PRESETS_BY_NAME["careless"]
    ranked = player.rank(board)
    allowed = {m.uci() for m, _ in player.candidates(ranked, preset)}
    picked = {player.choose(board, preset)[0].uci() for _ in range(40)}
    assert picked <= allowed
    # And it must actually sample, otherwise the preset does nothing.
    assert len(picked) > 1


def test_careless_is_careless_but_not_random(net):
    """It must reach well past the best move, and still refuse hopeless ones."""
    board = chess.Board()
    player = Player(net, seed=11)
    careless = PRESETS_BY_NAME["careless"]
    varied = PRESETS_BY_NAME["varied"]
    ranked = player.rank(board)
    assert len(player.candidates(ranked, careless)) > len(
        player.candidates(ranked, varied)
    ), "careless must be broader than varied"
    assert len(player.candidates(ranked, careless)) <= careless.top_k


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
    assert info["params"] == 1_168_002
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


# --- the attention layers -------------------------------------------------------------
# `verify_golden` already covers these: the reference logits come from a PyTorch model
# that has them, so a port where `_attention` is never reached fails the golden check
# outright. These two exist to say *which* thing broke when it does, because "worst delta
# 3.7" names no component.


def test_the_bundle_declares_where_its_attention_layers_go(net):
    """Placement cannot be inferred from the weights, so it must be recorded."""
    after = net.meta["arch"]["attention_after"]
    assert after, "a v6-or-later bundle must say which blocks attention follows"
    assert all(1 <= i <= net.n_blocks for i in after)
    for i in after:
        assert f"board_encoder.attention.{i}.qkv.weight" in net.w


def test_the_attention_layers_actually_change_the_trunk_output(net):
    """Zeroing the output projections must matter -- otherwise it is dead code.

    This is the failure a port can have while still looking correct: features computed
    and then discarded. It would read as a weak model, not as a bug.
    """
    import chess
    import numpy as np

    from capanet_play.featurise import FeatureConfig, featurise_position, move_indices

    config = FeatureConfig(**net.meta["feature_config"])
    planes, _, _, _ = featurise_position(chess.Board(), config, move_indices(config))

    live = net.squares(planes).copy()
    saved = {}
    for i in net.meta["arch"]["attention_after"]:
        key = f"board_encoder.attention.{i}.out.weight"
        saved[key] = net.w[key].copy()
        net.w[key] = np.zeros_like(net.w[key])
    try:
        muted = net.squares(planes)
        assert not np.allclose(live, muted, atol=1e-6), "attention is not wired in"
    finally:
        net.w.update(saved)


def test_a_transformer_stack_bundle_is_refused(net):
    """Refuse rather than silently run a model missing half its trunk."""
    import copy

    import pytest

    from capanet_play.net import CapaNet

    meta = copy.deepcopy(net.meta)
    meta["arch"]["attn_blocks"] = 3
    with pytest.raises(ValueError, match="SquareTransformer"):
        CapaNet(net.w, meta)


def test_varied_is_bounded_three_ways(net):
    """The relative floor, the absolute floor and the cap must all bind.

    Each one alone leaves a hole. `top_k` alone plays the nth move however bad it is. The
    relative floor alone scales down with the top move, so in a near-flat position -- the
    flattest here have p_max around 0.14 -- a 0.5x floor drops to 0.07 and was measured
    admitting up to six moves the model rates as weak outright. The absolute floor alone
    cannot collapse a peaked position to one move, because two distinct moves can both
    clear 15%.
    """
    import chess

    player = Player(net, seed=0)
    varied = PRESETS_BY_NAME["varied"]
    assert varied.min_p > 0.0 and varied.epsilon > 0.0 and varied.top_k > 1

    legal = list(chess.Board().legal_moves)

    # Peaked: the relative floor must collapse it, which the absolute floor cannot do.
    peaked = list(zip(legal[:4], [0.60, 0.22, 0.10, 0.08], strict=True))
    assert player.candidates(peaked, varied) == [peaked[0]]

    # Flat: the absolute floor must bound it, which the relative floor cannot do. The
    # relative floor here is 0.5 * 0.30 = 0.15 and would keep four moves; the absolute
    # one keeps two.
    flat = list(zip(legal[:5], [0.30, 0.25, 0.18, 0.15, 0.12], strict=True))
    kept = player.candidates(flat, varied)
    assert len(kept) == 2, kept
    assert all(p >= varied.epsilon for _, p in kept)

    # And where nothing at all clears the absolute floor, it is argmax -- not an empty
    # set, and not a fallback to the relative floor.
    very_flat = list(zip(legal[:5], [0.14, 0.13, 0.12, 0.11, 0.10], strict=True))
    assert player.candidates(very_flat, varied) == [very_flat[0]]

    # The cap must bind when both floors would admit more than three.
    wide = list(zip(legal[:5], [0.30, 0.29, 0.28, 0.27, 0.26], strict=True))
    assert len(player.candidates(wide, varied)) == varied.top_k


def test_varied_never_considers_an_alternative_below_its_absolute_floor(net):
    """Across real positions, the only move under epsilon may be the top move itself.

    When p_max is below epsilon nothing clears it and the top move survives as the
    fallback -- that is argmax, not a weak alternative, so it is the one allowed case.
    """
    import chess

    player = Player(net, seed=0)
    varied = PRESETS_BY_NAME["varied"]
    board = chess.Board()
    for _ in range(40):
        if board.is_game_over():
            break
        ranked = player.rank(board)
        for move, prob in player.candidates(ranked, varied):
            assert prob >= varied.epsilon or move == ranked[0][0]
        board.push(player.choose(board, varied)[0])
