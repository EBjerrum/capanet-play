"""CapaNet's forward pass in numpy, so the app needs neither PyTorch nor ONNX.

Why bother, when `torch.load` is one line? Because the model is 169,985 parameters -- 650
KiB of compressed weights -- and PyTorch is 1.5 GiB. Shipping the framework to run it
would make the download 2,400 times larger than the thing being downloaded, and it is the
download that decides whether a casual player ever tries this.

The network has no BatchNorm, no dropout at inference, and no dynamic control flow: it is
convolutions, ReLU, concatenation, one residual add, and a small MLP. All of that is a
dozen lines of numpy each. The only non-obvious part is the diagonal convolution, which
shears the board so diagonals become columns -- pure indexing, and the comment on
`_skew` explains it.

**This file is only trustworthy because it is checked.** `meta.json` carries 64 positions
with the logits PyTorch produces for them, and `verify_golden` reproduces them. A
transcription error here does not crash; it makes the model play slightly worse in a way
that looks like a weak model rather than a bug. So the check runs at startup, not just in
CI.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

BOARD = 8
SQUARES = 64
# The sheared board is 15 wide: a diagonal of an 8x8 board spans 15 columns once each row
# r has been shifted by (7 - r).
SKEW_WIDTH = 2 * BOARD - 1


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: tuple[int, int]) -> np.ndarray:
    """Cross-correlation, matching torch.nn.Conv2d (which does not flip the kernel).

    x [C, H, W], w [O, C, kh, kw], b [O] -> [O, H', W'].

    Accumulating one kernel offset at a time keeps every operation a single tensordot over
    the channel axis, vectorised across all output positions. For an 8x8 board the loop
    runs at most 25 times, so there is nothing to gain from im2col and a lot of clarity to
    lose.
    """
    c, h, wd = x.shape
    o, _, kh, kw = w.shape
    ph, pw = pad
    if ph or pw:
        padded = np.zeros((c, h + 2 * ph, wd + 2 * pw), dtype=x.dtype)
        padded[:, ph : ph + h, pw : pw + wd] = x
    else:
        padded = x
    ho = padded.shape[1] - kh + 1
    wo = padded.shape[2] - kw + 1
    out = np.repeat(b.reshape(o, 1, 1), ho * wo).reshape(o, ho, wo).astype(np.float32)
    for i in range(kh):
        for j in range(kw):
            out += np.tensordot(w[:, :, i, j], padded[:, i : i + ho, j : j + wo], axes=([1], [0]))
    return out


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0, out=x)


def _skew(x: np.ndarray, anti: bool) -> np.ndarray:
    """Shear [C, 8, 8] to [C, 8, 15] so that one diagonal direction becomes columns.

    Row r slides right by (7 - r) for the "\\" diagonals, which lines up every cell with
    the same (col - row) in one column; by r for the "/" diagonals, lining up equal
    (col + row). An (8, 1) kernel over the result then convolves *along* the diagonal.
    """
    c = x.shape[0]
    out = np.zeros((c, BOARD, SKEW_WIDTH), dtype=x.dtype)
    for r in range(BOARD):
        start = r if anti else BOARD - 1 - r
        out[:, r, start : start + BOARD] = x[:, r, :]
    return out


def _unskew(x: np.ndarray, anti: bool) -> np.ndarray:
    """Read each row back out of its shifted window -- the inverse of `_skew`."""
    c = x.shape[0]
    out = np.zeros((c, BOARD, BOARD), dtype=x.dtype)
    for r in range(BOARD):
        start = r if anti else BOARD - 1 - r
        out[:, r, :] = x[:, r, start : start + BOARD]
    return out


class CapaNet:
    """The network, loaded from a bundle directory, evaluating one position at a time."""

    def __init__(self, weights: dict[str, np.ndarray], meta: dict) -> None:
        self.w = weights
        self.meta = meta
        arch = meta["arch"]
        self.shapes: list[str] = list(arch["shapes"])
        self.n_blocks: int = int(arch["n_blocks"])
        self.residual: bool = bool(arch["residual"])
        if arch["trunk"] != "chessception" or arch["head_type"] != "gather":
            raise ValueError(
                f"this app implements the chessception/gather architecture; the bundle "
                f"says {arch['trunk']}/{arch['head_type']}"
            )

    @classmethod
    def load(cls, bundle: str | Path) -> CapaNet:
        bundle = Path(bundle)
        meta = json.loads((bundle / "meta.json").read_text())
        with np.load(bundle / "weights.npz") as data:
            weights = {k: data[k].astype(np.float32) for k in data.files}
        return cls(weights, meta)

    # --- the forward pass -------------------------------------------------------------

    def _branch(self, x: np.ndarray, block: int, i: int, shape: str) -> np.ndarray:
        p = f"board_encoder.blocks.{block}.branches.{i}"
        if shape == "point":
            # A 1x1 reduction and nothing else: the branch that looks at single squares.
            return _relu(_conv2d(x, self.w[f"{p}.0.weight"], self.w[f"{p}.0.bias"], (0, 0)))

        out = _relu(_conv2d(x, self.w[f"{p}.0.0.weight"], self.w[f"{p}.0.0.bias"], (0, 0)))
        if shape == "local":
            out = _conv2d(out, self.w[f"{p}.1.weight"], self.w[f"{p}.1.bias"], (1, 1))
        elif shape == "knight":
            out = _conv2d(out, self.w[f"{p}.1.weight"], self.w[f"{p}.1.bias"], (2, 2))
        elif shape == "file":
            out = _conv2d(out, self.w[f"{p}.1.weight"], self.w[f"{p}.1.bias"], (BOARD // 2, 0))
        elif shape == "rank":
            out = _conv2d(out, self.w[f"{p}.1.weight"], self.w[f"{p}.1.bias"], (0, BOARD // 2))
        elif shape in ("diag", "antidiag"):
            anti = shape == "antidiag"
            skewed = _skew(out, anti)
            conv = _conv2d(
                skewed,
                self.w[f"{p}.1.conv.weight"],
                self.w[f"{p}.1.conv.bias"],
                (BOARD // 2, 0),
            )
            # An even-sized kernel under symmetric padding leaves one extra row.
            out = _unskew(conv[:, :BOARD, :], anti)
        else:
            raise ValueError(f"unknown branch shape {shape!r}")
        # ReLU then crop, in that order, matching _branch's Sequential in the trunk.
        return _relu(out)[:, :BOARD, :BOARD]

    def squares(self, planes: np.ndarray) -> np.ndarray:
        """Trunk output: per-square features, [reduce_channels, 64]."""
        x = _relu(
            _conv2d(
                planes,
                self.w["board_encoder.stem.0.weight"],
                self.w["board_encoder.stem.0.bias"],
                (0, 0),
            )
        )
        for block in range(self.n_blocks):
            parts = [self._branch(x, block, i, s) for i, s in enumerate(self.shapes)]
            out = np.concatenate(parts, axis=0)
            x = out + x if self.residual and out.shape[0] == x.shape[0] else out
        x = _relu(
            _conv2d(
                x,
                self.w["board_encoder.reduce.0.weight"],
                self.w["board_encoder.reduce.0.bias"],
                (0, 0),
            )
        )
        return x.reshape(x.shape[0], SQUARES)

    def logits(
        self,
        planes: np.ndarray,
        scalars: np.ndarray,
        move_feats: np.ndarray,
        from_start: int,
        to_start: int,
    ) -> np.ndarray:
        """One logit per candidate move, in the order the moves were given."""
        if move_feats.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)

        per_square = self.squares(planes).T  # [64, C]
        from_idx = move_feats[:, from_start : from_start + SQUARES].argmax(axis=1)
        to_idx = move_feats[:, to_start : to_start + SQUARES].argmax(axis=1)
        origin = per_square[from_idx]
        target = per_square[to_idx]
        context = np.broadcast_to(per_square.mean(axis=0), origin.shape)
        scal = np.broadcast_to(scalars, (move_feats.shape[0], scalars.shape[0]))
        joint = np.concatenate([origin, target, context, move_feats, scal], axis=1)

        h = _relu(joint @ self.w["gather_head.mlp.0.weight"].T + self.w["gather_head.mlp.0.bias"])
        h = _relu(h @ self.w["gather_head.mlp.3.weight"].T + self.w["gather_head.mlp.3.bias"])
        return (h @ self.w["gather_head.mlp.5.weight"].T + self.w["gather_head.mlp.5.bias"])[:, 0]


def bundle_dir() -> Path:
    """Where the model lives, whether running from source or from a PyInstaller bundle."""
    import sys

    base = getattr(sys, "_MEIPASS", None)
    if base is not None:
        return Path(base) / "capanet_play" / "model"
    return Path(__file__).resolve().parent / "model"


def weights_fingerprint(bundle: str | Path) -> str:
    """A short hash of the weight file, for reporting which model is loaded."""
    import hashlib

    data = (Path(bundle) / "weights.npz").read_bytes()
    return hashlib.sha256(data).hexdigest()[:12]


def _bundle_is_readable(bundle: Path) -> bool:
    try:
        with zipfile.ZipFile(bundle / "weights.npz"):
            return True
    except (OSError, zipfile.BadZipFile):
        return False
