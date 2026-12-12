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
taken from real games people played online. It has about **1.2 million** internal settings tuned by that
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
| **Careless** | Chooses loosely, including moves it isn't confident about. Noticeably weaker |


It's around **1400** on its own internal rating ladder, so a club player will usually beat
it. Two caveats on that number, because it is softer than it looks: the ladder plays
strength-limited Stockfish, whose own rating scale is compressed at the bottom end, and the
estimate still moves with the time control. Treat 1400 as an upper bound.

The step up from the previous release is on much firmer ground, because the two were
played against each other directly: **+92 +- 7 Elo over 1000 games** (63.0% to 37.0%,
thirteen standard errors). Three training changes separate them, the largest being that
this model learns from a full distribution over every legal move rather than from a single
best move.