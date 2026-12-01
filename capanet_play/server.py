"""A local web app: one process, one browser tab, no configuration.

Why a server and a browser rather than a desktop GUI toolkit? Because the thing that
stops a casual player trying a chess engine is never the board -- it is installing a GUI
and then telling it where the engine lives. A local HTTP server removes that step
entirely: the executable starts, the browser opens, the board is there, and there is no
engine path to configure because the engine is in the same process.

Only the standard library is used for the serving. A web framework would add a dependency
and PyInstaller hooks to a program whose entire job is to answer a few dozen requests from
one player on one machine.

It binds to 127.0.0.1 and nothing else. Nothing here authenticates a request, so the
server must not be reachable from outside the machine it runs on.
"""

from __future__ import annotations

import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.svg

from .net import CapaNet, bundle_dir, weights_fingerprint
from .player import PRESETS, PRESETS_BY_NAME, Player
from .verify import GoldenMismatch, verify_golden

WEB = Path(__file__).resolve().parent / "web"


def web_dir() -> Path:
    """The static assets, whether running from source or from a PyInstaller bundle."""
    import sys

    base = getattr(sys, "_MEIPASS", None)
    if base is not None:
        return Path(base) / "capanet_play" / "web"
    return WEB


class Game:
    """One game, guarded by a lock because the browser can fire overlapping requests.

    The move list is the authority, not a FEN: pushing moves keeps castling rights,
    repetition history and the fifty-move counter correct, none of which a FEN alone
    carries completely.
    """

    def __init__(self, player: Player) -> None:
        self.player = player
        self.board = chess.Board()
        self.human_is_white = True
        self.preset = PRESETS_BY_NAME["best"]
        self.last_ranking: list[tuple[chess.Move, float]] = []
        self.lock = threading.Lock()

    def state(self) -> dict:
        board = self.board
        outcome = board.outcome(claim_draw=True)
        return {
            "fen": board.fen(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "humanIsWhite": self.human_is_white,
            "humanToMove": (board.turn == chess.WHITE) == self.human_is_white,
            "legal": [m.uci() for m in board.legal_moves],
            "history": [m.uci() for m in board.move_stack],
            "sanHistory": self._san_history(),
            "check": board.is_check(),
            "preset": self.preset.name,
            "over": outcome is not None,
            "result": outcome.result() if outcome else None,
            "termination": outcome.termination.name.lower() if outcome else None,
            # The engine's own view of the position it last moved from. This is the
            # reason to build a bespoke board rather than reuse a GUI: a searchless
            # policy engine has exactly one interesting thing to show, and no off-the-
            # shelf GUI shows it.
            "ranking": [
                {"uci": m.uci(), "p": round(p, 5)} for m, p in self.last_ranking[:12]
            ],
        }

    def _san_history(self) -> list[str]:
        replay = chess.Board()
        out = []
        for move in self.board.move_stack:
            out.append(replay.san(move))
            replay.push(move)
        return out

    def engine_move(self) -> None:
        if self.board.is_game_over(claim_draw=True):
            return
        move, ranked = self.player.choose(self.board, self.preset)
        self.last_ranking = ranked
        self.board.push(move)


class Handler(BaseHTTPRequestHandler):
    game: Game
    token: str
    info: dict
    server_version = "capanet-play"
    sys_version = ""

    def log_message(self, fmt: str, *args) -> None:
        # The default handler writes a line per request to stderr, which for a local
        # single-player app is noise that hides anything worth reading.
        pass

    # --- plumbing ---------------------------------------------------------------------

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # The page is served to itself only; no embedding, no sniffing.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json")

    def _authorised(self) -> bool:
        """A one-shot token in the URL the browser was opened with.

        Any page in any browser on this machine can reach a localhost port, so without
        this a stray web page could drive the game. It is not protecting anything
        valuable -- it is keeping the app honest about being single-user.
        """
        return self.headers.get("X-CapaNet-Token") == self.token

    # --- routes -----------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            html = (web_dir() / "index.html").read_text()
            html = html.replace("__TOKEN__", self.token)
            html = html.replace("__PIECES__", json.dumps(piece_svgs()))
            html = html.replace("__INFO__", json.dumps(self.info))
            html = html.replace("__PRESETS__", json.dumps(preset_payload()))
            self._send(200, html.encode(), "text/html; charset=utf-8")
        elif path == "/state":
            if not self._authorised():
                self._json({"error": "unauthorised"}, 403)
                return
            self._json(self.game.state())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorised():
            self._json({"error": "unauthorised"}, 403)
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "bad json"}, 400)
            return
        path = self.path.split("?")[0]
        game = self.game

        with game.lock:
            if path == "/new":
                game.board = chess.Board()
                game.last_ranking = []
                game.human_is_white = bool(payload.get("humanIsWhite", True))
                name = payload.get("preset", game.preset.name)
                game.preset = PRESETS_BY_NAME.get(name, game.preset)
                if not game.human_is_white:
                    game.engine_move()
                self._json(game.state())
            elif path == "/preset":
                name = payload.get("preset", "")
                if name not in PRESETS_BY_NAME:
                    self._json({"error": f"unknown preset {name!r}"}, 400)
                    return
                game.preset = PRESETS_BY_NAME[name]
                self._json(game.state())
            elif path == "/move":
                self._handle_move(payload)
            elif path == "/undo":
                # Two plies: the engine's reply and the move that provoked it, so the
                # player is handed back the same decision they just made.
                for _ in range(2):
                    if game.board.move_stack:
                        game.board.pop()
                game.last_ranking = []
                self._json(game.state())
            else:
                self._json({"error": "not found"}, 404)

    def _handle_move(self, payload: dict) -> None:
        game = self.game
        uci = str(payload.get("uci", ""))
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            self._json({"error": f"not a move: {uci!r}"}, 400)
            return
        if move not in game.board.legal_moves:
            self._json({"error": "illegal move", **game.state()}, 400)
            return
        if (game.board.turn == chess.WHITE) != game.human_is_white:
            self._json({"error": "not your turn", **game.state()}, 400)
            return
        game.board.push(move)
        game.engine_move()
        self._json(game.state())


def piece_svgs() -> dict[str, str]:
    """The 12 piece glyphs, from python-chess.

    8 KB in total, which is why this app needs no asset pipeline, no CDN and no board
    library: everything it draws is already a dependency. It also works offline, which a
    bundled executable has to.
    """
    return dict(chess.svg.PIECES)


def preset_payload() -> list[dict]:
    # `knobs` is formatted here rather than in the page, so what the player reads about a
    # preset is derived from the preset itself and cannot drift out of step with it.
    return [
        {"name": p.name, "label": p.label, "knobs": p.knobs(), "blurb": p.blurb}
        for p in PRESETS
    ]


def build(seed: int | None = None, skip_verify: bool = False) -> tuple[Game, dict]:
    """Load the model, check it against the golden vectors, and return a fresh game."""
    bundle = bundle_dir()
    net = CapaNet.load(bundle)
    player = Player(net, seed=seed)

    info = {
        "model": net.meta["name"],
        "params": net.meta["n_params"],
        "sourceCommit": net.meta["source_commit"][:8],
        "weights": weights_fingerprint(bundle),
        "verified": None,
    }
    if not skip_verify:
        # Deliberately fatal. An app that plays on after failing this is an app that
        # plays a model nobody has checked, and the symptom would be indistinguishable
        # from the model simply being weak.
        result = verify_golden(net, player.features)
        info["verified"] = result["checked"]
        info["worstDelta"] = result["worst_delta"]
    return Game(player), info


def serve(host: str = "127.0.0.1", port: int = 0, seed: int | None = None,
          skip_verify: bool = False) -> tuple[ThreadingHTTPServer, str]:
    game, info = build(seed=seed, skip_verify=skip_verify)
    token = secrets.token_urlsafe(16)

    handler = type("BoundHandler", (Handler,), {"game": game, "token": token, "info": info})
    httpd = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{httpd.server_port}/?t={token}"
    return httpd, url


__all__ = ["GoldenMismatch", "build", "serve"]
