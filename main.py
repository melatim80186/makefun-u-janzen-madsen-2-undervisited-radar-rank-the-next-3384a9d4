#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date", "games": [...]}) from the input file
and writes {"ranked": [...]} to the output file: the eligible games
(visits < 25,000) most likely to reach 100,000 total visits within the
30 days after the snapshot, likeliest first, at most 10.

Method (fitted on the 12 public practice snapshots, leave-one-out
validated): a gradient-boosted regression model predicts log10 of each
game's visits over the next 30 days from the shape of its 14-day history
(recent level, log-linear growth slope, acceleration, spike isolation,
age, favorites share, session length).  The predicted 30-day total is
turned into a breakout probability with a normal tail around the gap to
100,000 visits.  Picks are the highest-probability games; the list length
is the rounded expected number of breakouts (so quiet weeks get short
lists and viral weeks get the full ten).  A platform-wide drift gate
outputs an empty list when the week looks like a no-breakout week:
on such a week any pick scores 0 and an empty list scores 1.

Pure standard library, deterministic (no randomness, ties broken by game
id), and fast: a few hundred games through 200 small trees in well under
a second.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
SIGMA = 0.30          # spread (log10) of 30-day visits around the forecast
NO_BREAKOUT_TREND = -0.06   # median platform drift below this -> empty list
MAX_PICKS = 10


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _log_slope(days):
    """Slope of log(daily visits) against day index (OLS, positive days only)."""
    xs = []
    ys = []
    for i, v in enumerate(days):
        if v > 0:
            xs.append(float(i))
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _half_trend(daily):
    """Second-half minus first-half mean daily visits, relative to the first."""
    n = len(daily)
    if n < 2:
        return 0.0
    h = n // 2
    first = _mean(daily[:h])
    second = _mean(daily[h:])
    return (second - first) / max(first, 1.0)


def _features(game, week_trend):
    """The 20 features the fitted model was trained on, in order."""
    daily = [float(v) for v in game.get("daily_visits") or []]
    n = len(daily)
    visits = game.get("visits") or 0
    age = game.get("days_since_release") or 1
    if age < 1:
        age = 1
    last1 = daily[-1] if n else 0.0
    last3 = _mean(daily[-3:]) if n else 0.0
    last7 = _mean(daily[-7:]) if n else 0.0
    first7 = _mean(daily[:7]) if n else 0.0
    slope = _log_slope(daily)
    slope7 = _log_slope(daily[-7:])
    slope_first = _log_slope(daily[:7])
    slope = max(-0.2, min(0.35, slope))
    slope7 = max(-0.3, min(0.4, slope7))
    peak = max(daily) if n else 0.0
    mean_daily = _mean(daily)
    spike = peak / max(mean_daily, 1.0)
    prev4 = _mean(daily[-7:-3]) if n >= 7 else first7
    accel = last3 / max(prev4, 1.0)
    nz = sum(1 for v in daily if v > 0)
    ratios = []
    for i in range(n - 1):
        if daily[i] > 0 and daily[i + 1] > 0:
            ratios.append(math.log(daily[i + 1] / daily[i]))
    if len(ratios) >= 3:
        m = _mean(ratios)
        vol = math.sqrt(sum((r - m) ** 2 for r in ratios) / len(ratios))
    else:
        vol = 0.0
    recency = sum(daily) / max(visits, 1)
    gap = max(BREAKOUT_TARGET - visits, 1)
    # Damped projection: recent level grown at the (capped) slope with a
    # small daily decay, summed over the next 30 days.
    g = min(slope, 0.12)
    proj = last3 * sum((math.exp(g) * 0.97) ** k for k in range(1, 31))
    fav = (game.get("favorites") or 0) / max(visits, 1)
    sess = (game.get("avg_session_min") or 0.0) / 30.0
    return [
        math.log10(last3 + 1.0),
        slope,
        slope7,
        math.log10(gap),
        fav,
        sess,
        math.log10(age),
        accel,
        spike,
        1.0 if age <= 3 else 0.0,
        1.0 if age <= 7 else 0.0,
        nz / 14.0,
        math.log10(last7 + 1.0),
        math.log10(last1 + 1.0),
        vol,
        recency,
        week_trend,
        math.log10(proj / gap),
        slope_first,
        math.log10(first7 + 1.0),
    ]


def _load_model():
    """Load the fitted trees (weights.json next to this file)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "weights.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _predict(model, feats):
    """Sum of tree leaf values plus the baseline (leaf values already
    include the learning rate)."""
    total = model["b"]
    for tree in model["t"]:
        i = 0
        while True:
            node = tree[i]
            if len(node) == 1:
                total += node[0]
                break
            feat, thr, left, right = node
            i = left if feats[feat] <= thr else right
    return total


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _fallback_rank(games):
    """Simple recent-rate ranking, used only if the model file is missing:
    projected 30-day visits (last-3-day level, flat) over the gap to 100k."""
    scored = []
    for game in games:
        daily = game.get("daily_visits") or []
        last3 = _mean([float(v) for v in daily[-3:]]) if daily else 0.0
        gap = max(BREAKOUT_TARGET - (game.get("visits") or 0), 1)
        scored.append((last3 * 30.0 / gap, game["id"]))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    if not games:
        return []
    week_trend = _median([_half_trend([float(v) for v in (g.get("daily_visits") or [])])
                          for g in games])
    if week_trend < NO_BREAKOUT_TREND:
        return []  # no-breakout week: any pick scores 0, empty scores 1
    eligible = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_MAX]
    if not eligible:
        return []
    try:
        model = _load_model()
    except Exception:
        return _fallback_rank(eligible)
    probs = []
    for game in eligible:
        feats = _features(game, week_trend)
        mu = _predict(model, feats)
        gap = max(BREAKOUT_TARGET - (game.get("visits") or 0), 1)
        p = _phi((mu - math.log10(gap)) / SIGMA)
        probs.append((p, game["id"]))
    expected = sum(p for p, _ in probs)
    k = int(round(min(MAX_PICKS, max(1, expected))))
    probs.sort(key=lambda s: (-s[0], s[1]))
    return [gid for _, gid in probs[:k]]


def _find_case():
    """Locate the input file and its output path.

    Grading runs `python3 main.py` with no arguments: /input holds the
    single <id>.in and the answer goes to /output/<id>.out.  For local
    testing, input and output paths may be given as argv[1] and argv[2].
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file in /input")
    case = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, case + ".out")


def main():
    in_path, out_path = _find_case()
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
