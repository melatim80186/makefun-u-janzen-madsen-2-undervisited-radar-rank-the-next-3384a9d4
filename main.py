#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records and writes a ranked shortlist (at most
10) of the eligible games -- under 25,000 total visits -- most likely to
pass 100,000 total visits within the 30 days after the snapshot, likeliest
first.

Method: forecast, don't rank raw size. A gradient-boosted regression model
(200 small trees fitted on the 12 public practice snapshots, shipped as
weights.json) predicts log10 of each eligible game's visits over the next
30 days from the shape of its 14-day history. The prediction becomes a
breakout probability through a normal tail around the gap to 100,000
visits (spread 0.35 in log10). Picks are the highest-probability games,
and the list length is the rounded expected number of breakouts -- short
lists on quiet weeks, the full ten on viral weeks.

Week-kind gate: the platform-wide drift (median second-half vs first-half
daily visits across all games, ineligible ones included) detects the week
kind. Below -0.06 the week looks like a no-breakout week, and the program
outputs an empty list -- on such a week any pick scores 0 and an empty
list scores 1.

Pure Python 3 standard library, deterministic (no randomness, ties broken
by game id), ~50-100 ms per snapshot -- far inside the 2 s cap.

Usage: the grader runs `python3 main.py` with no arguments: it reads the
single `<id>.in` from /input and writes `<id>.out` to /output. Locally:
`python3 main.py <snapshot.in> <answer.out>`.
"""

import json
import math
import os
import sys

TARGET_VISITS = 100000
ELIGIBLE_UNDER = 25000
SIGMA = 0.35
GATE_DRIFT = -0.06
MAX_PICKS = 10


def _ols_slope(xs, ys):
    """Least-squares slope of ys against xs (both plain sequences)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _median(values):
    ordered = sorted(values)
    m = len(ordered)
    if m == 0:
        return 0.0
    if m % 2:
        return ordered[m // 2]
    return 0.5 * (ordered[m // 2 - 1] + ordered[m // 2])


def _platform_drift(games):
    """Median per-game drift (second half vs first half of daily visits).

    Computed over ALL games, ineligible ones included: the whole
    platform's drift is what reveals the week kind.
    """
    drifts = []
    for game in games:
        daily = game.get("daily_visits") or []
        n = len(daily)
        if n == 0:
            drifts.append(0.0)
            continue
        half = n // 2
        first = sum(daily[:half])
        second = sum(daily[half:])
        drifts.append((second - first) / (first + 1.0))
    return _median(drifts)


def _game_features(game, drift):
    """Twenty features, all computable from the snapshot alone.

    Recent level uses the median of the last 3 days, not the mean: a
    one-day spike (a game flat at ~90 visits that prints 2601 on the
    last day) must not masquerade as a high recent rate. The last
    feature is the growth slope over the game's active days only
    (days with visits), so a 2-day-old launch's steep rise is not
    diluted by its pre-release zeros.
    """
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(daily)
    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    session = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 1)
    if age < 1:
        age = 1.0

    log_daily = [math.log10(v + 1.0) for v in daily]
    last = daily[-1] if n else 0.0
    tail3 = daily[-3:] if n else [0.0]
    ordered3 = sorted(tail3)
    last3 = ordered3[len(ordered3) // 2]
    last7 = sum(daily[-7:]) / min(7, n) if n else 0.0
    mean_all = sum(daily) / n if n else 0.0

    slope_full = _ols_slope(list(range(n)), log_daily)
    k7 = min(7, n)
    slope_last7 = _ols_slope(list(range(k7)), log_daily[-k7:]) if k7 else 0.0
    slope_first7 = _ols_slope(list(range(k7)), log_daily[:k7]) if k7 else 0.0

    if n >= 7:
        prior = daily[n - 7:n - 3]
    else:
        prior = daily[:max(1, n - 3)]
    prior_mean = sum(prior) / len(prior) if prior else 0.0
    accel = math.log10((last3 + 1.0) / (prior_mean + 1.0))
    spike = math.log10((max(daily) + 1.0) / (mean_all + 1.0)) if n else 0.0

    fav_share = favorites / visits if visits > 0 else 0.0
    recency = sum(daily[-7:]) / visits if visits > 0 else 0.0

    # Damped 30-day projection from the recent rate: extrapolate the
    # last-7-day growth rate geometrically for 30 days, capped so a
    # hot streak cannot project absurd totals.
    rate = 10.0 ** slope_last7 - 1.0
    if rate > 0.5:
        rate = 0.5
    elif rate < -0.3:
        rate = -0.3
    if abs(rate) < 1e-9:
        projected = 30.0 * last3
    else:
        projected = last3 * ((1.0 + rate) ** 30 - 1.0) / rate
        cap = 30.0 * last3 * 50.0
        if projected > cap:
            projected = cap
    projection = math.log10(1.0 + projected)

    gap = math.log10(max(TARGET_VISITS - visits, 1.0))
    last_share = last / sum(daily) if n and sum(daily) > 0 else 0.0

    active = [v for v in log_daily if v > 0.0]
    if len(active) >= 2:
        slope_active = _ols_slope(list(range(len(active))), active)
    else:
        slope_active = 0.0

    return [
        math.log10(last + 1.0),        # 0  last-day level
        math.log10(last3 + 1.0),       # 1  last-3-day median level
        math.log10(last7 + 1.0),       # 2  last-7-day mean level
        slope_full,                    # 3  log-linear slope, full window
        slope_last7,                   # 4  log-linear slope, last 7 days
        slope_first7,                  # 5  log-linear slope, first 7 days
        accel,                         # 6  acceleration, last 3 vs prior 4
        spike,                         # 7  spike isolation, peak vs mean
        math.log10(age),               # 8  age in days
        1.0 if age <= 3 else 0.0,      # 9  very new launch
        1.0 if age <= 7 else 0.0,      # 10 new launch
        fav_share,                     # 11 favorites share
        session,                       # 12 session length (minutes)
        recency,                       # 13 share of visits arrived recently
        projection,                    # 14 damped 30-day projection
        drift,                         # 15 platform-wide drift
        math.log10(visits + 1.0),      # 16 log total visits
        gap,                           # 17 log gap to 100,000 visits
        last_share,                    # 18 last-day share of 14-day total
        slope_active,                  # 19 growth slope over active days
    ]


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _predict_log10_next30(weights, features):
    """Traverse the fitted tree ensemble (pure stdlib re-implementation)."""
    total = weights["base"]
    for tree in weights["trees"]:
        feat = tree["f"]
        thr = tree["t"]
        left = tree["l"]
        right = tree["r"]
        value = tree["v"]
        node = 0
        while True:
            f = feat[node]
            if f < 0:
                total += value[node]
                break
            if features[f] <= thr[node]:
                node = left[node]
            else:
                node = right[node]
    return total


def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _rank_snapshot(snapshot, weights):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    if not games:
        return []
    drift = _platform_drift(games)
    if drift < GATE_DRIFT:
        # Looks like a no-breakout week: any pick scores 0, empty scores 1.
        return []
    scored = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= ELIGIBLE_UNDER:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        features = _game_features(game, drift)
        predicted = _predict_log10_next30(weights, features)
        gap = math.log10(max(TARGET_VISITS - float(visits), 1.0))
        prob = _normal_cdf((predicted - gap) / SIGMA)
        scored.append((prob, gid))
    if not scored:
        return []
    # Likeliest first; ties broken by game id so output is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    expected = sum(prob for prob, _ in scored)
    count = int(round(expected))
    if count < 1:
        count = 1
    elif count > MAX_PICKS:
        count = MAX_PICKS
    return [gid for _, gid in scored[:count]]


def _resolve_paths(argv):
    """Work out (input_path, output_path) for this run.

    The grader runs `python3 main.py` with no arguments: the single
    `<id>.in` is mounted at /input and the answer goes to /output as
    `<id>.out`. The harness may instead stage the case in the
    directories named by MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR,
    which take precedence when set. With two arguments, use them as
    input and output paths.
    """
    if len(argv) >= 3:
        return argv[1], argv[2]
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    for candidate in (input_dir, "input"):
        try:
            names = sorted(
                name for name in os.listdir(candidate) if name.endswith(".in")
            )
        except OSError:
            continue
        if names:
            stem = names[0][:-3]
            return (
                os.path.join(candidate, names[0]),
                os.path.join(output_dir, stem + ".out"),
            )
    # Last resort: first .in file in the working directory.
    names = sorted(
        name for name in os.listdir(".") if name.endswith(".in")
    )
    if names:
        stem = names[0][:-3]
        return names[0], stem + ".out"
    raise SystemExit("no snapshot input file found")


def main(argv):
    input_path, output_path = _resolve_paths(argv)
    with open(input_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    weights = _load_weights()
    ranked = _rank_snapshot(snapshot, weights)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
