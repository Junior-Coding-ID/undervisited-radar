# Undervisited Radar — Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Junior-Coding-ID/undervisited-radar/rank.svg)](https://make.fun/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Junior-Coding-ID/undervisited-radar/reward.svg)](https://make.fun/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox
Breakout"** (slug `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`,
$500 prize pool, top 15 paid, #1 $151). Final Round 3 deadline: Monday
7 Dec 2026 03:00 WIB.

## What it does

Given one snapshot of undervisited Roblox games (`/input/<id>.in` — daily
visits, favorites, session length, age), it ranks the games most likely to
break out to 100k visits within 30 days, and writes
`{"ranked": [...]}` to `/output/<id>.out`.

## Model — V4.1 OAAR-Lite, final pick V4-B (GBDT depth-2)

- **Target (training only):** clipped log future-to-gap margin
  `ỹ = max(−2, ln(max(1, visits30d − visits)/(100000 − visits)))`,
  with tail-upweighting (`wtail = 1 + 2·1[ymargin ≥ −0.5]`).
- **Features:** 21 (11 V2R features + 6 new snapshot features + 4
  interactions). Full definitions in `BUKTI-SUBMIT.md`.
- **Model:** hand-rolled pure-NumPy gradient-boosted trees, depth 2,
  25 trees, lr 0.08, Huber δ=0.5, `min_child 40`, `reg_lambda 20`.
  (V4-A weighted-Huber linear regressor was built first and beaten by
  +14.0 LOSO Jval — see `BUKTI-SUBMIT.md`.)
- **Calibration:** Platt scaling fit out-of-fold inside each LOSO fold
  (`κ=2.688, θ0=0.531`) — used for the none-gate veto and the J(k)
  shortlist optimizer.
- **None-gate:** frozen from V2R (two-stage, macro (D, W) + veto
  `τp1 = 0.65`).
- **Shortlist:** J(k) optimizer over regime posterior (quiet/normal/viral).

## Results (LOSO 12-fold, practice weeks)

| Metric | V2R (live) | V4-B (this entry) |
|---|---|---|
| LOSO Jval | 68.0 | **84.0** |
| Uniform Jval (25/25/25/25) | 69.44 | **86.11** |
| Normal pass@0.4 | 0/3 | **3/3** |
| None | 3/3 | **3/3** |
| False-empty | 0/9 | **0/9** |
| Mean nDCG breakout | 0.4614 | **0.5750** |
| Breakout pass@0.4 | 5/9 | **8/9** |
| Dev checker (in-sample) | 68/100 | **100/100 (13/13)** |

All promotion gates H1–H5 / P1–P7 pass. Full validation log, per-week
scores and the gate table: `BUKTI-SUBMIT.md`.

## Run

```sh
python3 main.py            # server mode: single *.in in /input
python3 main.py <case-id>  # argument mode
```

Python stdlib only, no network, fully deterministic (byte-identical
outputs across runs). Runtime ~0.06–0.09 s per case.

## Files

- `main.py` — the whole program (stdlib only).
- `weights.json` — fitted weights: GBDT trees, Platt, standardization,
  regime means, none/breakout reference vectors.
- `LICENSE` — MIT.
- `BUKTI-SUBMIT.md` — full validation evidence.
