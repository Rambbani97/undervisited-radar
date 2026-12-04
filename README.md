# Undervisited Radar — forecaster

`main.py` (Python 3.13, stdlib only, no network) ranks the eligible games
(under 25,000 visits) most likely to pass 100,000 visits within 30 days.

## Method

Two small models fitted on the 12 public practice snapshots, averaged:

1. **Logistic regression** — P(breakout) from 21 per-game features:
   recent daily level, log-linear growth rate (full window and last 7 days),
   recent acceleration, window growth, favorites share, session length,
   spike-ness (max vs recent level, max vs pre-spike baseline, days since
   peak, last-day vs max), history length, age, visits still needed,
   platform drift, and new-launch flags. Spike-then-fade games are
   penalised; steady growers with high favorites share and long sessions
   rank up.
2. **Log-future ridge** — regresses log(future 30-day visits + 1) on the
   same features and turns it into P(future visits >= 100,000 − visits)
   with a normal residual.

Picks: averaged probability ≥ 0.15, at most 10, highest first. When the
platform drift (second-half vs first-half daily visits over all games)
is below 1.074 the week looks like a no-breakout week, so the answer is
the empty list — a single pick there would score 0.

## Validation (leave-one-snapshot-out, real score)

Mean dev score ≈ 0.56 over the 12 practice snapshots; all 3 no-breakout
weeks answered with the empty list; the brief example scores 1.0.
Deterministic: identical bytes on repeated runs. Runtime ≈ 0.1 s per case.
