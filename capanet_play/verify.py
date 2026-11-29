"""Check that this app reproduces the logits PyTorch produced for the same positions.

This is the load-bearing test of the whole project. The app reimplements two things that
were written somewhere else: the forward pass (in numpy, see `net.py`) and the
featurisation (vendored from chessnet). Neither reimplementation crashes when it is
wrong. A permuted branch order, a missing feature group, a ReLU applied before a crop
instead of after -- each produces plausible-looking logits that rank moves slightly
differently, and the result reads as "the model is weak" rather than "the app is broken".

So the bundle ships 64 positions with the reference logits, and this runs at startup.
Startup rather than only CI, because the failure we most need to catch is a bundle and an
app that were built from different commits -- which CI, building both at once, cannot see.
"""

from __future__ import annotations

import numpy as np

# Logits are stored rounded to 4 decimals, and float32 convolutions accumulate in a
# different order in numpy than in PyTorch's BLAS, so exact equality is not the right
# test. This tolerance is far tighter than any real mistake: the smallest error we care
# about -- one feature group missing -- moves logits by whole units.
TOLERANCE = 2e-2


class GoldenMismatch(RuntimeError):
    pass


def verify_golden(net, featuriser, limit: int | None = None) -> dict:
    """Recompute the bundle's golden positions. Raises GoldenMismatch on disagreement.

    `featuriser` is a callable (fen) -> (planes, scalars, move_feats, move_ucis), which
    keeps this function independent of how the features are produced.
    """
    golden = net.meta["golden"]
    if limit is not None:
        golden = golden[:limit]
    if not golden:
        raise GoldenMismatch("the bundle carries no golden positions to check against")

    worst = 0.0
    worst_fen = ""
    for case in golden:
        planes, scalars, feats, ucis, from_start, to_start = featuriser(case["fen"])
        if ucis != case["moves"]:
            raise GoldenMismatch(
                f"move generation disagrees for {case['fen']}:\n"
                f"  expected {case['moves'][:6]}...\n"
                f"  got      {ucis[:6]}...\n"
                "The featuriser is out of step with the bundle -- re-export it."
            )
        got = net.logits(planes, scalars, feats, from_start, to_start)
        want = np.array(case["logits"], dtype=np.float32)
        delta = float(np.abs(got - want).max()) if want.size else 0.0
        if delta > worst:
            worst, worst_fen = delta, case["fen"]

    if worst > TOLERANCE:
        raise GoldenMismatch(
            f"logits differ from the reference by up to {worst:.4f} "
            f"(tolerance {TOLERANCE}), worst at {worst_fen}.\n"
            "The numpy forward pass or the vendored featuriser does not match the "
            "model the bundle was exported from."
        )
    return {"checked": len(golden), "worst_delta": worst, "tolerance": TOLERANCE}
