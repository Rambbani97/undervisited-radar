# Undervisited Radar — forecaster (round 2)

`main.py` (Python 3, standard library only, no network) ranks the eligible
games (under 25,000 visits) most likely to pass 100,000 visits within 30 days.

## How it works

Each game gets a spike-robust breakout score — winsorized daily visits
(3× the active-days median) so one-day spikes cannot fake growth, a blended
log-linear growth slope, the recent level against the visits still needed to
reach 100,000, plus capped favorites-share and session-length bonuses and
penalties for spikes that already peaked and faded and for very old games —
then the list length adapts to the week type read from the ineligible games'
platform drift: empty when the platform is falling, ten picks in a viral
week, otherwise only the games clearing a score threshold.

## Run locally

```sh
python3 main.py <input-file>.in <output-file>.out
```

With no arguments it reads the single case in `/input/` and writes the
answer to `/output/`. Dev result on the 13 public examples: mean score
0.740, 13/13 pass the 0.4 bar, brief example 1.0, all three no-breakout
weeks answered with the empty list. Deterministic: identical bytes on
repeated runs. Runtime about 0.05 s per case.
