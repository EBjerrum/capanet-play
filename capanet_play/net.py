"""CapaNet's forward pass in numpy, so the app needs neither PyTorch nor ONNX.

Why bother, when `torch.load` is one line? Because the model is 169,985 parameters -- 650
KiB of compressed weights -- and PyTorch is 1.5 GiB. Shipping the framework to run it
would make the download 2,400 times larger than the thing being downloaded, and it is the
download that decides whether a casual player ever tries this.

The network has no BatchNorm, no dropout at inference, and no dynamic control flow: it is
convolutions, ReLU, concatenation, residual adds, two self-attention layers over the 64
squares, and a small MLP. All of that is a dozen lines of numpy each. Two parts are not
obvious: the diagonal convolution, which shears the board so diagonals become columns
(pure indexing -- see `_skew`), and the attention layers, which are a LayerNorm, one
fused QKV projection, a four-head softmax over 64 tokens, and a zero-initialised output
projection back into the residual stream (see `_attention`).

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


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """torch.nn.LayerNorm over the last axis. x [N, C] -> [N, C].

    Normalises each *token* against its own mean and variance, not against the batch, so
    one position at a time gives the same answer as a batch of 256 -- which is what makes
    the golden check meaningful at all.

    Biased variance and eps *inside* the sqrt, both matching PyTorch. eps outside, or the
    unbiased (n-1) denominator, shifts every logit by a small amount -- the exact class of
    error that reads as "the model is weak" rather than as a bug.
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)  # biased, as torch does
    return (x - mean) / np.sqrt(var + 1e-5) * gamma + beta


def _softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over the last axis, max-subtracted so a large logit cannot overflow."""
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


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
        # Which convolution blocks are followed by an attention layer, 1-indexed, and how
        # the attention is shaped. Older bundles predate attention and carry neither key;
        # an empty list is then exactly right, so `.get` rather than a version check.
        self.attention_after: list[int] = [int(i) for i in arch.get("attention_after", [])]
        self.attn_dim: int = int(arch.get("attn_dim", 64))
        self.attn_heads: int = int(arch.get("attn_heads", 4))
        # The head MLP's Linear layers, READ OFF the weight file rather than hardcoded.
        # `nn.Sequential` numbers every child, parameter-free ones included, so training
        # with `dropout: 0.0` drops the `nn.Dropout` modules and shifts every later
        # Linear down: v8-scale shipped 0/3/5 and v12-continued is 0/2/4, with identical
        # shapes and an identical 1,168,002 parameters. Hardcoded positions meant a new
        # checkpoint failed to load for a reason that had nothing to do with the model.
        self.mlp_layers: list[int] = sorted(
            int(k.split(".")[2])
            for k in weights
            if k.startswith("gather_head.mlp.") and k.endswith(".weight")
        )
        if not self.mlp_layers:
            raise ValueError("bundle carries no gather_head.mlp.*.weight tensors")
        if arch["trunk"] != "chessception" or arch["head_type"] != "gather":
            raise ValueError(
                f"this app implements the chessception/gather architecture; the bundle "
                f"says {arch['trunk']}/{arch['head_type']}"
            )
        if self.attn_dim % self.attn_heads:
            raise ValueError(
                f"attn_dim {self.attn_dim} does not divide into {self.attn_heads} heads"
            )
        # Refuse rather than quietly skip. A bundle exported from a transformer-stack
        # checkpoint has weights this file does not implement, and running it without the
        # stack would produce a working app that plays a different, worse model -- the
        # failure mode this whole file is written to avoid.
        if int(arch.get("attn_blocks", 0)):
            raise ValueError(
                "this bundle carries a SquareTransformer stack "
                f"(attn_blocks={arch['attn_blocks']}), which this app does not implement"
            )
        missing = [
            f"board_encoder.attention.{i}.qkv.weight"
            for i in self.attention_after
            if f"board_encoder.attention.{i}.qkv.weight" not in self.w
        ]
        if missing:
            raise ValueError(
                f"the bundle's arch says attention after blocks {self.attention_after} "
                f"but these weights are absent: {missing}"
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

    def _attention(self, x: np.ndarray, block: int) -> np.ndarray:
        """One SquareAttention layer: self-attention over the 64 squares. [C, 8, 8] in/out.

        What it adds over the convolution branches is *content-dependent* routing. Every
        branch mixes a fixed geometric set of squares -- the file branch mixes a column
        whatever stands on it. Attention decides which squares talk to which from what is
        standing on them, which the Chessception design structurally cannot express.

        Three details are worth stating because each one is silent when wrong:

        * The positional encoding enters the **attention branch only**. The residual path
          is exactly the input, which is what makes the layer an identity at
          initialisation. Adding it to `x` instead would change the trunk's output even
          with the attention zeroed out.
        * The encoding is **factorised** into 8 file vectors plus 8 rank vectors, added as
          rank[r] + file[f]. Not 64 square vectors.
        * `out` is zero-initialised in training, so a freshly-initialised layer
          contributes nothing. In a trained checkpoint it does not, and a transcription
          error here is invisible except through the golden vectors.
        """
        p = f"board_encoder.attention.{block}"
        c = x.shape[0]
        dim, heads = self.attn_dim, self.attn_heads
        head_dim = dim // heads

        # [8 ranks, 1, C] + [1, 8 files, C] -> [8, 8, C], then flatten to [64, C] in the
        # same rank-major order as torch's flatten(2) on [C, 8, 8].
        rank = self.w[f"{p}.positional.rank"][:, None, :]
        file = self.w[f"{p}.positional.file"][None, :, :]
        tokens = x.reshape(c, SQUARES).T + (rank + file).reshape(SQUARES, c)

        normed = _layer_norm(tokens, self.w[f"{p}.norm.weight"], self.w[f"{p}.norm.bias"])
        qkv = normed @ self.w[f"{p}.qkv.weight"].T + self.w[f"{p}.qkv.bias"]
        q, k, v = (qkv[:, i * dim : (i + 1) * dim] for i in range(3))

        # [64, dim] -> [heads, 64, head_dim]. torch views as [64, heads, head_dim] and
        # transposes, so the head axis is the *slower* one within each row: head h owns
        # columns [h*head_dim, (h+1)*head_dim). Splitting the other way silently mixes
        # heads and still produces finite logits.
        q, k, v = (t.reshape(SQUARES, heads, head_dim).transpose(1, 0, 2) for t in (q, k, v))

        # scaled_dot_product_attention's default scale, no mask: every square sees every
        # square, which is the point.
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(head_dim)
        attended = _softmax(scores) @ v                        # [heads, 64, head_dim]
        attended = attended.transpose(1, 0, 2).reshape(SQUARES, dim)

        back = attended @ self.w[f"{p}.out.weight"].T + self.w[f"{p}.out.bias"]
        return x + back.T.reshape(c, BOARD, BOARD)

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
            # `attention_after` is 1-indexed on blocks, matching the trunk's
            # `enumerate(self.blocks, start=1)` and the ModuleDict keys.
            if (block + 1) in self.attention_after:
                x = self._attention(x, block + 1)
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

        h = joint
        last = len(self.mlp_layers) - 1
        for i, idx in enumerate(self.mlp_layers):
            h = h @ self.w[f"gather_head.mlp.{idx}.weight"].T
            h = h + self.w[f"gather_head.mlp.{idx}.bias"]
            if i < last:
                h = _relu(h)
        return h[:, 0]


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
