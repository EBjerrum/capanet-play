![CapaNet-play](ressources/Capanet_Hero1.png)

> "I see only one move ahead, but it is always the correct one."
>
> — attributed to José Raúl Capablanca

Play chess against **CapaNet** in your browser. Download one file, run it, play.

Most chess engines think by searching — playing out thousands of possible futures before
deciding. CapaNet doesn't. It looks at the board once, scores every legal move, and plays
one. That's the whole thing. It answers instantly, and it either sees a move or it
doesn't, which is a different sort of opponent to play.

It learned from about **27 million positions** — roughly half a million games' worth —
taken from real games people played online, with the best move in each one worked out by
a very strong engine. It has about **1.2 million** internal settings tuned by that
process, which is small as these things go, and the reason the whole engine fits in one
modest download.

## Run it

Download the file for your platform from the latest build and run it. It opens a browser
tab. There's nothing to set up.

From source:

```bash
pip install -e .
python -m capanet_play
```

## What you get

A board you click to move on, and CapaNet's own ranking of the position it just moved
from — every legal move with the score it gave it. That part is worth a look: you can see
what it nearly played, and whether the decision was close.

Three styles to play against:

| style | what it does |
|---|---|
| **Best move** | Always its top choice. Strongest, but you get the same game every time. |
| **Varied** | Chooses among the moves it genuinely likes. A different game every time, and barely weaker. |
| **Careless** | Chooses loosely, including moves it isn't confident about. Noticeably weaker — the one to beat it on. |

**Varied** is the one to play. Where one move is clearly right, it plays that move. Where
the position is open and several moves are reasonable, it picks among them. Different
game each time, without it handing you a piece.

## What it's bad at, so you can tell that from a bug

It's around **1200** on its own internal rating test, so a club player will usually beat
it. More specifically:

* **It never looks ahead.** A trap two moves deep is invisible to it, unless the shape of
  the position happens to be one it recognises.
* **It doesn't know when it's winning.** It has no sense of "I'm a rook up, just be
  careful", so it can drift in a won position and let it slip away.
* **Endgames are its weakest part.** It has little feel for walking a pawn home.
* **Varied and Careless really are weaker.** That's the point of them. For its best
  chess, use Best move.
