# Undervisited Radar — Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/melatim80186/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/melatim80186/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) — 500 USDC, top 15 paid. The program reads one snapshot of Roblox games and names the eligible games — under 25,000 total visits — most likely to reach 100,000 total visits within the 30 days after the snapshot, most likely first, at most ten of them.

## How it works

Rank by forecast, not by size. A gradient-boosted regressor of 200 trees, fitted on the 12 public practice snapshots, predicts the base-ten log of each eligible game's visits over the next 30 days from twenty features of its 14-day history:

- **Recent level** — last day, last-3-day median, last-7-day mean.
- **Growth slopes** — full 14 days, last 7, first 7, and the active window.
- **Acceleration** — whether growth itself is speeding up or slowing down.
- **Spike isolation** — a lone spike that fades is a trap; sustained growth is the signal.
- **Age and new-launch flags** — how old the game is and whether it just launched.
- **Staying power** — favorites share and session length.
- **The gap to 100,000 visits**, a damped 30-day projection, and the platform-wide drift.

The forecast becomes a breakout probability through a normal tail around the 100,000 gap (spread 0.35 in log10). The answer lists the highest probabilities first, and its length is the rounded expected breakout count, clamped between 1 and 10.

A week-kind gate guards the quiet weeks: when median platform drift (second-half vs first-half daily visits, all games) falls below −0.06, the week reads as a no-breakout week and the program answers with an empty list.

Pure Python 3 standard library, no randomness, deterministic — 51–136 ms per snapshot against a 2-second cap.

## Validation

- **All 13 dev examples pass**: 100 out of 100 in-sample. Toy example 1.0; quiet weeks 0.61 / 0.77 / 1.0; normal weeks 0.72 / 0.72 / 0.80; viral weeks 0.91 / 0.94 / 1.0; no-breakout weeks 1.0 three times, with empty lists.
- **Honest leave-one-snapshot-out estimate: 9.52 out of 12**, still 12 of 12 above the 0.4 bar.
- **The kit's own local grader scores 100 out of 100.**

## Known weaknesses

- Some breakouts are flat at the snapshot and only start rising inside the 30 days after — accepted misses.
- Brand-new games with 1–3 days of history are the hardest calls.
- Quiet weeks are the weakest kind.

## Files

- `main.py` — the entry program (standard library only).
- `weights.json` — the fitted tree ensemble (200 trees) the program reads.
- `LICENSE` — MIT.

## Notes

- The answer is always valid JSON: a ranked list of at most ten eligible ids, or an empty list.
- No network, no third-party imports.
- Games released under 14 days ago have zeros for days before release, and the program handles that — as well as the shorter 7-day toy example shape.
