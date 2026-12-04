# Undervisited Radar — Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/melatim80186/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/melatim80186/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
"Undervisited Radar: Rank the Next Roblox Breakout" ($500 USDC, top 15 paid).

Given one snapshot of Roblox games, the program names the eligible games —
under 25,000 total visits — most likely to reach 100,000 total visits in the
30 days after the snapshot, most likely first, at most ten of them.

## Idea

Rank by forecast, not by size. A gradient-boosted regressor (200 trees,
fitted on the 12 public practice snapshots) predicts the base-ten log of each
eligible game's visits over the next 30 days. The prediction uses twenty
features drawn from the 14-day history alone:

- level: last-day count, last-3-day median (spike-proof) and last-7-day mean;
- shape: log-linear slopes over the full 14 days, the last 7, the first 7,
  and the active window; acceleration (last 3 days vs the 4 before);
  spike isolation (peak day vs 14-day mean) — a lone spike that fades is a
  trap, sustained multi-day growth is the real signal;
- age: days since release, plus flags for launches 3 days old or fewer and
  7 days old or fewer;
- staying power: favorites as a share of visits, and session length;
- context: the gap to 100,000 visits, a damped 30-day projection from the
  recent rate, and the platform-wide drift.

The forecast becomes a breakout probability through a normal tail around
the 100,000 gap (spread 0.35 in log10). The answer lists the highest
probabilities first, and its length is the rounded expected breakout count
(clamped 1–10): short on quiet weeks with only 2–4 breakouts, the full ten
on viral weeks with 11–18.

Week-kind gate: median platform drift (second-half vs first-half daily
visits, every game including ineligible ones) tells the week kind. Under
−0.06 the week reads as a no-breakout week, so the program answers with an
empty list — on such a week any pick scores 0 and an empty list scores 1.

Pure Python 3 standard library, no randomness (ties break by game id),
51–136 ms per snapshot against the 2 s cap, byte-identical output on
repeat runs.

## Running it

The grader runs the program with no arguments: it reads the case from the
input directory and writes the answer to the output directory (directories
come from the harness environment, falling back to /input and /output).
Locally you can pass the snapshot and answer paths as arguments instead.

## Validation (kit checker, dev examples)

| example | score | bar | result |
| --- | --- | --- | --- |
| ex1 (toy) | 1.0000 | 1.0 | pass |
| p01 (quiet) | 0.6131 | 0.4 | pass |
| p02 (quiet) | 0.7654 | 0.4 | pass |
| p03 (quiet) | 1.0000 | 0.4 | pass |
| p04 (normal) | 0.7227 | 0.4 | pass |
| p05 (normal) | 0.7227 | 0.4 | pass |
| p06 (normal) | 0.8020 | 0.4 | pass |
| p07 (viral) | 0.9149 | 0.4 | pass |
| p08 (viral) | 0.9364 | 0.4 | pass |
| p09 (viral) | 1.0000 | 0.4 | pass |
| p10 (no-breakout) | 1.0000 | 0.4 | pass |
| p11 (no-breakout) | 1.0000 | 0.4 | pass |
| p12 (no-breakout) | 1.0000 | 0.4 | pass |

All 13 dev examples pass (100/100 in-sample; the model was fitted on the
12 practice snapshots). The honest leave-one-snapshot-out estimate is
9.52/12, still 12/12 above the 0.4 bar, and the kit's own local grader
scores 100/100 over the 13 examples.

Known weaknesses: some breakouts are flat at the snapshot and only start
rising inside the 30 days after — nothing in the snapshot predicts them,
so they are accepted misses. Brand-new games (1–3 days of history) are the
hardest calls, and quiet weeks are the weakest kind (one miss costs a lot
when only 2–4 breakouts exist).

## Files

- `main.py` — the entry program (stdlib only).
- `weights.json` — fitted tree ensemble (200 trees) the program reads.
- `LICENSE` — MIT.

## Notes for the grader

- The answer is always valid JSON: a ranked list of at most ten eligible
  game ids, or an empty list when the week reads as a no-breakout week.
- No network, no randomness, no third-party imports — the program reads
  only the snapshot file and the weights file next to it.
- A game released fewer than 14 days before the snapshot has zeros for the
  days before its release; the program handles that shape, and the shorter
  7-day toy example shape too.
