# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Junior-Coding-ID/undervisited-radar/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Junior-Coding-ID/undervisited-radar/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for **Undervisited Radar: Rank the Next Roblox Breakout**
(`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`, $500, top 15).
Ranks the eligible Roblox games (`visits < 25,000`) most likely to reach
100,000 visits within 30 days. Python 3.13, standard library only.

## How it works

- **Features** (per game, from the despiked active slice): log level
  (`z_last`, `z_last3`), WLS log-slope `b_rob` with `L/(L+2)` shrinkage,
  Spearman trend `C_trend`, quality `z_fav` + `z_ses` (separate),
  `z_rate`, `age_z` (young breaks out more), `growth14`, `cv`,
  `sp_fade` (peaked-then-faded penalty). Despike winsorisation
  (2.5x / 1.5x) precedes all slope/trend features.
- **Model**: logistic regression, coefficients fitted on the 12 practice
  snapshots (leave-one-week-out validated), Platt-calibrated
  (`kappa`, `theta0`).
- **Regime**: Gaussian-likelihood posterior over quiet/normal/viral from
  platform drift (`D` = median mature log-growth, `W` = fraction growing),
  blended 85/15 with the base prior; breakout-count prior `P(B)` per regime.
- **List length**: `J(k)` optimizer — maximises the mean over bars
  {0.2, 0.4, 0.6} of P(nDCG_k >= bar) via exact ESP enumeration over the
  top 10 (tie-break: expected nDCG, then shorter list).
- **Empty list**: two-stage gate (default OFF). Veto: `M_med > -0.02` or
  top `p >= 0.60` never empties. Stage 1: `D <= -0.10`, `W <= 0.32`.
  Stage 2: distance to the two nearest zero-week references in `(D, W)`
  space vs the nearest breakout week.

## Files

- `main.py` — the whole program (I/O `/input/<id>.in` -> `/output/<id>.out`).
- `weights.json` — fitted constants (means, scales, coefficients,
  calibration, gate thresholds, regime means, Stage-2 references).
- `README.md`, `LICENSE` (MIT).

## Validation (LOSO, 12 practice weeks)

- **Jval 68.0** (baseline best composite + gate: 28), pass@0.4 **5/9**,
  none weeks **3/3**, false-empty **0/9**, mean nDCG 0.596.
- Challengers in the same LOSO: Gemini S_g 52.0 (fails ex1: returns `[]`),
  ChatGPT S1.1 48.0 (uncalibrated scores veto the empty gate), Huber
  path 18.0 (log-outcome target rewards old/big games).
- ex1: `["g114"]`, score 1.00. Deterministic (byte-identical over 2 runs),
  < 0.5 s/test.

## Run

```sh
python3 main.py <id>   # reads /input/<id>.in, writes /output/<id>.out
```
