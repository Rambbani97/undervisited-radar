"""Undervisited Radar: Rank the Next Roblox Breakout (round 2).

Forecaster: for every eligible game (visits < 25000) build a spike-robust
score of how likely it is to reach 100000 visits within 30 days, rank the
games by that score, and return an adaptively short list.

Design, in words:
- Daily visits are winsorized at three times the median of the game's active
  (non-zero) days. This kills the one-day spike games: a flat game that
  suddenly jumps to thousands of visits for a day or two looks like a steep
  grower to a plain log-linear fit, but after winsorizing it is flat again,
  and spikes that fade within days never reach 100k.
- Growth is the log-linear slope of the winsorized active series, blended
  70% whole-window / 30% last-seven-days, clipped to a sane range. The level
  is the mean of the last three winsorized days. The score is the log of the
  projected gain (level times an exponential horizon of 14 days at that
  slope) minus the log of the visits still needed to reach 100k, plus small
  bonuses for the favorites share and the average session length, which the
  rules say carry staying power, minus penalties for a large spike ratio
  and for very old games.
- Brand-new launches (one or two active days, or three to four) are scored
  on their own scale: their level is high and their slope is unreliable, so
  they are ranked by level plus a strong favorites/session quality term,
  with a small penalty so they do not crowd out proven steady growers.
- The week type is read from the platform drift of the ineligible games
  (mean of the last three daily totals over the mean of the first three).
  A falling platform (drift below 0.95) means a week where nothing breaks
  out, so the answer is the empty list. A strongly rising platform (above
  1.18) is a viral week: always pick ten. Otherwise the list length is the
  number of games whose score clears a threshold (-2.0 in quiet weeks,
  -2.3 otherwise), because the score's denominator grows with the list
  length: in a quiet week with two breakouts, ten picks can never pass,
  while two or three good picks can.
- Everything is deterministic: fixed constants, a tie-break on game id,
  no randomness, no network, standard library only.
"""

import json
import math
import os
import statistics
import sys

VISITS_CAP = 25000
TARGET = 100000
MAX_PICKS = 10

# Tuned constants (fitted on the 12 public practice snapshots only).
WINSOR_MULT = 3.0
HORIZON = 14.0
SLOPE_BLEND = 0.3
SLOPE_MIN = -0.05
SLOPE_MAX = 0.35
FAV_WEIGHT = 3.0
SESS_WEIGHT = 0.5
SESS_CAP = 25.0
SPIKE_PENALTY = 1.0
DECAY_PENALTY = 2.0
OLD_AGE_PENALTY = 0.5
OLD_AGE = 60
DRIFT_EMPTY = 0.95
DRIFT_VIRAL = 1.18
DRIFT_QUIET = 1.05
THRESH_QUIET = -2.0
THRESH_NORMAL = -2.3


def log_slope(values):
    """Slope of log(values) against time, ordinary least squares."""
    n = len(values)
    if n < 2:
        return 0.0
    logs = [math.log(v if v > 0 else 1) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(logs) / n
    denom = sum((x - mean_x) ** 2 for x in range(n))
    if denom == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y)
               for x, y in zip(range(n), logs)) / denom


def platform_drift(games):
    """Ratio of the ineligible games' recent daily total to their early one."""
    ineligible = [g for g in games if g.get("visits", 0) >= VISITS_CAP]
    if not ineligible:
        return 1.0
    length = min(len(g.get("daily_visits") or []) for g in ineligible)
    if length < 4:
        return 1.0
    early = sum(sum(g["daily_visits"][t] for g in ineligible)
                for t in range(3)) / 3.0
    late = sum(sum(g["daily_visits"][t] for g in ineligible)
               for t in range(length - 3, length)) / 3.0
    if early <= 0:
        return 1.0
    return late / early


def game_score(game):
    """Spike-robust breakout score; higher means more likely to break out."""
    daily = game.get("daily_visits") or []
    first = next((i for i, v in enumerate(daily) if v > 0), len(daily))
    active = daily[first:]
    na = len(active)
    if na == 0:
        return -99.0
    visits = game.get("visits", 0)
    need = TARGET - visits
    if need <= 0:
        return -99.0
    fav = game.get("favorites", 0) / visits if visits > 0 else 0.0
    # Session length is capped: an extreme value (e.g. 50 minutes) is an
    # outlier, not twice the staying power of a 25-minute session.
    sess = min(game.get("avg_session_min", 0.0) or 0.0, SESS_CAP)
    age = game.get("days_since_release", 0) or 0

    median = statistics.median(active)
    cap = WINSOR_MULT * max(1, median)
    winsorized = [v if v < cap else cap for v in active]
    spike = max(active) / max(1, median)

    penalty = 0.0
    if spike > 4:
        penalty += SPIKE_PENALTY * min(2.0, math.log(spike / 4.0))
    if age > OLD_AGE:
        penalty += OLD_AGE_PENALTY
    # A spike that already peaked and is fading: the peak day sits at
    # least two days before the end and the last day is far below it.
    # Smooth growers keep rising to the end, so they are untouched.
    peak = max(active)
    peak_pos = active.index(peak)
    if na >= 5 and peak_pos <= na - 3 and active[-1] < 0.6 * peak:
        penalty += DECAY_PENALTY * (1.0 - active[-1] / max(1, peak))

    last3 = sum(winsorized[-3:]) / len(winsorized[-3:])
    if na <= 2:
        # One or two days of history: level plus staying-power quality.
        return (math.log(max(1, active[-1])) - math.log(need)
                + 2.0 * fav + 0.09 * sess - 0.8 - penalty)
    slope_full = log_slope(winsorized)
    slope_last = log_slope(winsorized[-7:])
    slope = (1.0 - SLOPE_BLEND) * slope_full + SLOPE_BLEND * slope_last
    if na <= 4:
        # Young launch: level plus quality plus only positive growth.
        return (math.log(max(1, last3)) - math.log(need)
                + 6.0 * max(0.0, slope) + 2.0 * fav + 0.07 * sess
                - penalty)
    slope = max(SLOPE_MIN, min(SLOPE_MAX, slope))
    return (math.log(max(1, last3)) + HORIZON * slope - math.log(need)
            + FAV_WEIGHT * fav + SESS_WEIGHT * sess / 10.0 - penalty)


def rank_games(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    scored = []
    for game in games:
        if game.get("visits", 0) < VISITS_CAP:
            scored.append((game_score(game), game.get("id", "")))
    # Highest score first; game id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    if drift > DRIFT_VIRAL:
        count = MAX_PICKS
    else:
        threshold = THRESH_QUIET if drift < DRIFT_QUIET else THRESH_NORMAL
        count = sum(1 for score, _ in scored if score > threshold)
    count = max(0, min(MAX_PICKS, count))
    return [gid for _, gid in scored[:count]]


def find_case():
    """Locate the single input case: argv paths, else /input, else cwd."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    input_dir = "/input"
    output_dir = "/output"
    if os.path.isdir(input_dir):
        names = sorted(n for n in os.listdir(input_dir)
                       if n.endswith(".in"))
        if names:
            name = names[0]
            return (os.path.join(input_dir, name),
                    os.path.join(output_dir, name[:-3] + ".out"))
    if len(sys.argv) >= 2:
        path = sys.argv[1]
        return path, os.path.join(output_dir,
                                  os.path.basename(path)[:-3] + ".out")
    raise SystemExit("no input case found")


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    ranked = rank_games(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
