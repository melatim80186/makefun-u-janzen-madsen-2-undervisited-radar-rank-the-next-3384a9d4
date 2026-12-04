# Undervisited Radar — Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/melatim80186/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/melatim80186/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
"Undervisited Radar: Rank the Next Roblox Breakout" ($500 USDC, top 15 paid).

The program reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10) of the eligible games — under 25,000 total visits —
most likely to pass 100,000 total visits within the 30 days after the
snapshot, likeliest first.

## How it works

Forecast, don't rank raw size. A gradient-boosted regression model
(`weights.json`, 200 small trees fitted on the 12 public practice
snapshots) predicts log10 of each game's visits over the next 30 days from
the shape of its 14-day history:

- recent level (last-1 / last-3 / last-7 day means) and log-linear growth
  slope over the full 14 days, the last 7 days, and the first 7 days;
- acceleration (last 3 days vs the previous 4) and spike isolation
  (peak day vs the 14-day mean) — one-day spikes that fade are a trap,
  steady multi-day growth persists;
- age (days since release) and new-launch flags — a 3-day-old game with
  steep growth is a different bet from an old flat game;
- retention signals (favorites share, session length) as adjustments on
  the growth forecast;
- the gap to 100,000 visits: a game at 24,000 needs only ~76,000 more,
  a game at 2,000 needs ~98,000.

The predicted 30-day total becomes a breakout probability via a normal
tail around the gap (spread 0.30 in log10). Picks are the
highest-probability games, and the list length is the rounded expected
number of breakouts — short lists on quiet weeks (2–4 breakouts), the
full ten on viral weeks (11–18).

Week-kind gate: the platform-wide drift (median second-half vs
first-half daily visits across all games, ineligible ones included)
detects the week kind. Below −0.06 the week looks like a no-breakout
week, and the program outputs an empty list — on such a week any pick
scores 0 and an empty list scores 1.

Pure Python 3 standard library, deterministic (no randomness, ties broken
by game id), ~40–95 ms per snapshot — far inside the 2 s cap.

## Usage

The grader runs `python3 main.py` with no arguments: it reads the single
`<id>.in` from `/input` and writes `<id>.out` to `/output`. Locally:

```sh
python3 main.py <snapshot.in> <answer.out>
```

## Validation (kit checker, dev examples)

| example | score | bar | result |
| --- | --- | --- | --- |
| ex1 (toy) | 1.0000 | 1.0 | pass |
| p01 (quiet) | 0.6131 | 0.4 | pass |
| p02 (quiet) | 1.0000 | 0.4 | pass |
| p03 (quiet) | 0.7654 | 0.4 | pass |
| p04 (normal) | 0.7227 | 0.4 | pass |
| p05 (normal) | 0.8319 | 0.4 | pass |
| p06 (normal) | 0.6921 | 0.4 | pass |
| p07 (viral) | 0.9052 | 0.4 | pass |
| p08 (viral) | 0.8701 | 0.4 | pass |
| p09 (viral) | 1.0000 | 0.4 | pass |
| p10 (no-breakout) | 1.0000 | 0.4 | pass |
| p11 (no-breakout) | 1.0000 | 0.4 | pass |
| p12 (no-breakout) | 1.0000 | 0.4 | pass |

All 13 dev examples pass (100/100 in-sample; the model was fitted on the
12 practice snapshots). Honest leave-one-snapshot-out estimate: 9.19/12
practice score sum, 12/12 above the 0.4 bar.

Known weaknesses: a few games are flat at the snapshot and only start
rising inside the 30 days after — nothing in the snapshot predicts those,
so they are accepted misses. Brand-new games (1–3 days of history) are
the hardest calls: their latent growth barely shows in the data.

## Files

- `main.py` — the entry program (stdlib only).
- `weights.json` — fitted tree ensemble (200 trees) the program reads.
- `LICENSE` — MIT.
