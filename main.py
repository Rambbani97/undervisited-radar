"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot per case from MAKEFUN_INPUT_DIR (default /input),
writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR (default /output).

Method: two models fitted on the 12 public practice snapshots, averaged.
  (1) logistic regression P(breakout) on 21 per-game features;
  (2) ridge regression of log(future 30-day visits + 1), turned into
      P(future visits >= 100000 - visits) with a normal residual.
A game is picked when the averaged probability is >= 0.15, at most 10,
highest first. When the platform drift (second-half vs first-half daily
visits over all games) is below 1.074 the week looks like a no-breakout
week, so the answer is the empty list.

Stdlib only, no network, deterministic (fixed tie-break by game id).
"""
import json
import math
import os

# --- fitted constants (logistic regression, 21 features) ---
LOGIT_W = [0.511654, 0.257845, -0.635359, -0.17453, -0.126616, 0.334144,
           0.240188, -0.365481, 0.518222, 0.151216, -0.21208, 0.070112,
           0.411738, 0.029048, 0.22199, 0.278662, 0.125291, 0.145686,
           -0.005596, 0.479904, 0.675925]
LOGIT_B = -4.696053
LOGIT_MU = [4.712229, 0.019402, 0.024799, 0.601462, 1.081104, 0.052467,
            0.694935, 0.531269, 0.677333, 0.852258, 3.651685, 11.446982,
            1.236141, 0.095484, 0.561861, 1.041696, 3.488123, 1.755375,
            5.462796, -3.362939, 0.122027]
LOGIT_SD = [1.546112, 0.090799, 0.134619, 1.713925, 1.931331, 0.029847,
            0.387407, 0.516211, 0.269529, 0.287697, 1.480906, 0.071477,
            0.212167, 0.293882, 1.759991, 0.423413, 2.217338, 2.228066,
            4.712191, 1.620323, 0.536433]

# --- fitted constants (log-future ridge; last coef is the intercept) ---
LOGFUT_KEEP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 20]
LOGFUT_COEF = [1.233531, 0.687065, -0.529632, -0.324018, -0.350425, 0.061041,
               0.068293, -0.431355, 0.112513, -0.164888, -0.176382, 0.087392,
               -0.070887, 0.376476, 0.253693, 0.384303, 0.373588, -0.027155,
               -0.066823, 8.00947]
LOGFUT_MU = [4.712229, 0.019402, 0.024799, 0.601462, 1.081104, 0.052467,
             0.694935, 0.531269, 0.677333, 0.852258, 3.651685, 1.236141,
             0.095484, 0.561861, 1.041696, 3.488123, 1.755375, 5.462796,
             0.122027]
LOGFUT_SD = [1.546112, 0.090799, 0.134619, 1.713925, 1.931331, 0.029847,
             0.387407, 0.516211, 0.269529, 0.287697, 1.480906, 0.212167,
             0.293882, 1.759991, 0.423413, 2.217338, 2.228066, 4.712191,
             0.536433]
LOGFUT_SIGMA = 0.655826

PICK_THRESH = 0.15
DRIFT_EMPTY = 1.074
MAX_PICKS = 10
TARGET = 100000
ELIGIBLE_UNDER = 25000


def loglin_rate(d):
    """Daily log-linear growth rate over the nonzero days (0 if < 3)."""
    pts = [(i, math.log(x)) for i, x in enumerate(d) if x > 0]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    return math.exp(slope) - 1.0


def clip_rate(r):
    return -0.2 if r < -0.2 else (0.5 if r > 0.5 else r)


def features(g, drift):
    """21 per-game features, in the exact order the fitted models expect."""
    d = g["daily_visits"]
    n = len(d)
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else last3
    mx = max(d)
    imax = d.index(mx)
    nz = sum(1 for x in d if x > 0)
    rate = loglin_rate(d)
    rate7 = loglin_rate(d[-7:])
    visits = g["visits"]
    need = TARGET - visits
    pre = [x for x in d[:imax] if x > 0]
    base = sorted(pre)[len(pre) // 2] if pre else 0
    fav = g["favorites"] / visits if visits > 0 else 0.0
    if fav > 1.0:
        fav = 1.0
    return [
        math.log(last3 + 1.0),
        clip_rate(rate),
        clip_rate(rate7),
        math.log((last3 + 1.0) / (prev3 + 1.0)),
        math.log((last7 + 1.0) / (first7 + 1.0)),
        fav,
        g["avg_session_min"] / 20.0,
        math.log((mx + 1.0) / (last3 + 1.0)),
        d[-1] / mx if mx else 0.0,
        nz / 14.0,
        math.log(g["days_since_release"] + 1.0),
        math.log(need if need > 1 else 1),
        drift,
        1.0 if nz <= 3 else 0.0,
        math.log(mx + 1.0) if nz <= 3 else 0.0,
        d[-1] / (last3 + 1.0),
        math.log(base + 1.0),
        math.log((mx + 1.0) / (base + 1.0)),
        float(n - 1 - imax),
        math.log((last3 * 30.0 + 1.0) / (need + 1.0)),
        rate * math.log(last3 + 1.0),
    ]


def sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def prob_breakout(feat, need):
    """Average of the logistic P(breakout) and the log-future P(crossing)."""
    z = LOGIT_B
    for j, w in enumerate(LOGIT_W):
        z += w * (feat[j] - LOGIT_MU[j]) / LOGIT_SD[j]
    p1 = sigmoid(z)
    mu_log = LOGFUT_COEF[-1]
    for k, j in enumerate(LOGFUT_KEEP):
        mu_log += LOGFUT_COEF[k] * (feat[j] - LOGFUT_MU[k]) / LOGFUT_SD[k]
    z2 = (math.log(need + 1.0) - mu_log) / LOGFUT_SIGMA
    p2 = 0.5 * (1.0 - math.erf(z2 / math.sqrt(2.0)))
    return 0.5 * (p1 + p2)


def platform_drift(games):
    """Second-half vs first-half daily visits over all games in the snapshot."""
    first = 0
    last = 0
    for g in games:
        d = g["daily_visits"]
        k = len(d) // 2
        first += sum(d[:k])
        last += sum(d[k:])
    return last / first if first > 0 else 1.0


def rank_snapshot(snap):
    games = snap.get("games", [])
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_UNDER:
            continue
        d = g["daily_visits"]
        if not d:
            continue
        feat = features(g, drift)
        p = prob_breakout(feat, TARGET - g["visits"])
        scored.append((-p, g["id"]))
    scored.sort()
    return [gid for negp, gid in scored if -negp >= PICK_THRESH][:MAX_PICKS]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap)
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
