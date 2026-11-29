# capanet-play

Play against **CapaNet** in your browser. Download one file, run it, play.

CapaNet is a searchless chess engine: it scores every legal move once and plays one of
them. There is no search tree, no depth, no thinking time. It either sees the move or it
does not — which makes it interesting to play, and makes its mistakes interesting to look
at.

This repository is the **deployment** half. The engine is developed, trained and measured
in `chessnet`, which carries the training code, the data pipeline and the experiment log.
Nothing from that side is needed to play.

## Run it

Download the executable for your platform from the latest build and run it. It opens a
browser tab; there is no engine path to configure, because the engine is in the same
process.

From source:

```bash
pip install -e .
python -m capanet_play
```

## What you get

* A board, click to move.
* **CapaNet's own ranking of the position it just moved from** — every legal move with
  the probability it gave it. This is the part no off-the-shelf chess GUI will show you,
  and for a policy-only engine it is the whole story.
* Three styles:

  | style | picks from | temperature | what it feels like |
  |---|---|---|---|
  | `default` | top 1 | — | always its best move; deterministic |
  | `casual` | top 3 | 0.7 | varied games, no obvious giveaways |
  | `careless` | top 6 | 1.6 | noticeably weaker, makes real mistakes |

  `default` ignores temperature entirely, which is why the presets move both knobs.

## Known weaknesses, so you can tell them from bugs

CapaNet v3 is around 1200–1250 Elo on its own internal ladder, so a club player will beat
it. Two specific things are worth knowing before you conclude something is broken:

* **It struggles to convert won endgames.** Its features carry no repetition history and
  no move history, so under `default` — which is deterministic — a winning position can
  become a shuffling loop. This is structural, not an evaluation error, and it is being
  worked on. Playing `casual` or `careless` breaks the loops.
* **It has never seen a search.** Deep tactics that need more than one ply of foresight
  are not something it can do, by construction. Where it looks strong is positional:
  piece placement that pays off later, learned from imitating stronger players.

## No PyTorch

The network is 169,985 parameters — 650 KiB of weights. PyTorch is 1.5 GiB, so shipping
the framework to run it would make the download 2,400 times larger than the model.

`capanet_play/net.py` runs the forward pass in numpy instead: convolutions, ReLU, one
residual add, and a small MLP, plus an indexing trick for the diagonal convolutions. The
dependency list is `python-chess` and `numpy`.

That is only safe because it is checked. `capanet_play/model/meta.json` carries 64
positions together with the logits PyTorch produced for them, and the app recomputes them
**at startup** and refuses to run if they disagree. A transcription error in a numpy
reimplementation does not crash — it ranks moves slightly differently, and the symptom is
indistinguishable from a weak model. The check is what tells those two apart, and it runs
on your machine rather than only in CI, because the failure most worth catching is an app
and a bundle built from different commits.

## Updating the model

From a `chessnet` checkout, with both repositories side by side:

```bash
python scripts/export_player_bundle.py \
  --checkpoint zoo/v3.ckpt --name v3 \
  --out ../capanet-play/capanet_play/model \
  --vendor ../capanet-play/capanet_play/featurise
```

That writes the weights, the metadata, fresh golden vectors, and re-copies the
featurisation with the commit it came from. The featuriser is **generated, not edited** —
local changes to `capanet_play/featurise/` will be overwritten, and will fail the golden
check first.
