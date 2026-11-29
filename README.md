# capanet-play

> "I see only one move ahead, but it is always the correct one."
> — attributed to José Raúl Capablanca

Play against **CapaNet** in your browser. Download one file, run it, play.

CapaNet is a _searchless_ chess engine: it scores every legal move once and plays one of
them. There is no search tree, no depth, no thinking time, so response is lightning fast. CapaNet either sees the move or it does not — which maybe makes it interesting to play.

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

  | style | picks from | temperature | what it feels like |
  |---|---|---|---|
  | `default` | top 1 | — | always its "best" move; deterministic |
  | `casual` | top 3 | 0.7 | varied games |
  | `careless` | top 6 | 1.6 | noticeably weaker |

  `default` ignores temperature entirely, which is why the presets move both knobs.

## Known weaknesses, so you can tell them from bugs

CapaNet v3 is around 1200–1250 Elo on its own internal ladder, so a club player will likely beat
it. 


