# CapaNet-play

> "I see only one move ahead, but it is always the correct one."
>
> — attributed to José Raúl Capablanca

Play against **CapaNet** in your browser. Download one file, run it, play.

CapaNet is a _searchless_ chess engine: it scores every legal move once and plays one of
them. There is no search tree, no depth, no iterative "thinking" time, so response is
lightning fast. CapaNet either sees the move or it does not — which maybe makes it
interesting to play.

**1.17 million parameters**, trained on about **27 million positions** — roughly half a
million games' worth. The positions come from human games on Lichess; the move it was
taught in each one is **Stockfish 16's best move, not the human's**, so it is imitating
an engine's choices in the positions humans actually reach rather than imitating human
play. Its trunk is seven hard-coded piece-geometry convolutions (rank, file, both
diagonals, knight, local, point) with two self-attention layers over the 64 squares.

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
  the probability it gave it. 

* Three styles:

  | style | considers | plays its top move | what it feels like |
  |---|---|---|---|
  | **Best move** | its best move only | always | deterministic — one game per opening |
  | **Varied** | anything ≥ half as likely as its best | ~48% of positions | every game different |
  | **Careless** | up to 6 moves, ≥ 5% as likely as its best | ~5% of positions | noticeably weaker |

  **Varied** cuts by *probability*, not by rank, and that is the whole point. A "top 3"
  setting plays the third-ranked move whether the model gave it 30% or 0.4% — so in a
  position where one move is forced, it plays the junk. Measured on this checkpoint over
  60 positions, a top-3 setting was willing to play a move it rated **9.2%**, while the
  worst move **Varied** would even consider averaged **41.7%**. Both produce a different
  game every time; only one of them does it without handing you a piece.

  So **Varied** is the one to play. It gives you variety where the position is genuinely
  open and quietly plays the best move where it is not.

## Known weaknesses, so you can tell them from bugs

This checkpoint picks Stockfish 16's own best move **48.2%** of the time, on 62,560
held-out positions it never trained on. Its rating against a strength-limited Stockfish
is still being measured; the model this one replaces came in around 1200–1250 Elo, and
this one is expected somewhere in the low 1300s to mid 1400s. Either way a club player
will likely beat it.

(That 48.2% is not comparable to the agreement figures quoted for earlier CapaNet
releases, which measured agreement with the *human* move on a different validation set.
Changing what the target is changes what agreement means, so the two numbers are on
different scales and only the head-to-head rating compares them.)

More specifically, and all of these are the architecture rather than bugs:

* **No search means no tactics it cannot see in one look.** It has no value head and no
  lookahead, so a combination two moves deep is invisible unless the pattern itself is
  familiar.
* **It does not know it is winning.** With no value head it cannot tell a won endgame
  from a drawn one, which is why it can drift and allow a repetition from a winning
  position. The app declines a repetition when it is ahead on material, which is a
  heuristic standing in for the missing head.
* **Endgames are its weakest phase.** Nothing in its input encodes passed pawns,
  promotion distance or the square rule.
* **Varied and Careless are genuinely weaker than Best move.** The floor bounds how far
  down its own ranking it will go; it cannot tell "second-best by a hair" from "drops a
  piece", because the number it works from is its confidence about which move is best,
  not an estimate of how bad the alternatives are. 


