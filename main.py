#!/usr/bin/env python3
"""Undervisited Radar v2 — rank the next Roblox breakout (make.fun).

Contract (kit competition.yaml / RULES.txt): the grader runs
`python3 main.py` with NO arguments and NO stdin; each test stages
exactly one file /input/<id>.in and expects /output/<id>.out.
So when no case id is given on the command line, this program
discovers it by listing the single *.in file in the input directory.
An explicit <id> argument is still accepted as an override
(for local harness runs).

Output: {"ranked": [...]} — at most 10 game ids, all with
visits < 25000, or an empty list when the week looks like a
no-breakout week. Python 3.13 stdlib only, no network,
fully deterministic (no randomness anywhere).

Model (design fase2, locked): logistic regression over
level/trend/quality features computed on a despiked daily-visits
series, calibrated to a breakout probability p_g; a continuous
regime mixture over the platform drift; a J(k) list-length
optimizer maximising P(nDCG >= bar) over bars {0.2, 0.4, 0.6};
a two-stage empty-list gate with a structural veto.
All fitted constants live in weights.json next to this file.

Test-only env overrides: UV_INPUT_DIR, UV_OUTPUT_DIR, UV_WEIGHTS_PATH.
"""
import json
import math
import os
import sys

BARS = (0.2, 0.4, 0.6)
# Prior P(B = number of breakouts) per latent regime, from the design.
PRIOR_B = {
    "quiet": {1: 0.15, 2: 0.30, 3: 0.30, 4: 0.20, 5: 0.05},
    "normal": {1: 0.02, 2: 0.02, 3: 0.03, 4: 0.18, 5: 0.18, 6: 0.18,
               7: 0.18, 8: 0.18, 9: 0.02, 10: 0.01},
    "viral": {9: 0.025, 10: 0.025, 11: 0.11875, 12: 0.11875, 13: 0.11875,
              14: 0.11875, 15: 0.11875, 16: 0.11875, 17: 0.11875,
              18: 0.11875},
}
REGIMES = ("quiet", "normal", "viral")


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 700 else 1.0
    e = math.exp(x) if x > -700 else 0.0
    return e / (1.0 + e)


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def avg(xs):
    return sum(xs) / len(xs) if xs else 0.0


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def load_weights():
    path = os.environ.get("UV_WEIGHTS_PATH") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "weights.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ---------- despike: isolated-spike winsorisation ----------
def despike(a):
    """Return the series with isolated spikes winsorised.

    Interior: a day > 2.5x the median of its neighbours (with both
    neighbours < 0.6x the day) is capped at 1.5x that median.
    Edge: a last-day spike (ratio > 2.5 vs previous 3 days, and the
    3 days before that were flat, hpre < 0.15) is capped at 1.5x the
    previous-3 median. Momentum features use this cleaned series;
    the raw last day is still kept as a level feature."""
    n = len(a)
    if n < 3:
        return list(a)
    out = list(a)
    for t in range(1, n - 1):
        lo = a[max(0, t - 2):t]
        hi = a[t + 1:t + 3]
        if not lo or not hi:
            continue
        mt = med(lo + hi)
        if (a[t] + 5.0) / (mt + 5.0) > 2.5 \
                and med(lo) < 0.6 * a[t] and med(hi) < 0.6 * a[t]:
            out[t] = min(a[t], 1.5 * mt)
    if n >= 4:
        prev3 = med(out[-4:-1])
        e = (out[-1] + 5.0) / (prev3 + 5.0)
        if n >= 7:
            prevprev3 = med(out[-7:-4])
            hpre = math.log((prev3 + 5.0) / (prevprev3 + 5.0))
            edge = e > 2.5 and hpre < 0.15
        else:
            edge = e > 2.5
        if edge:
            out[-1] = min(out[-1], 1.5 * prev3)
    return out


# ---------- platform macro features (design section 4.2) ----------
def macro_features(games, nd):
    """Median log-growth of established games (D = M_med), the share
    growing (W), the share up (M_up). Only defined for 14-day
    snapshots; ex1 (7 counts) has no macro signal."""
    res = {"D": None, "W": None, "M_up": None, "n_macro": 0}
    if nd != 14:
        return res
    est = [g for g in games if g.get("days_since_release", 0) >= 14
           and sum(g["daily_visits"][:7]) >= 70]
    if len(est) < 10:
        est = [g for g in games if g.get("days_since_release", 0) >= 14
               and sum(g["daily_visits"][:7]) >= 10]
    if not est:
        return res
    rs = [math.log((sum(g["daily_visits"][7:14]) + 10.0) /
                   (sum(g["daily_visits"][:7]) + 10.0)) for g in est]
    res["D"] = med(rs)
    res["W"] = sum(1 for r in rs if r > 0.04) / len(rs)
    res["M_up"] = sum(1 for r in rs if r > 0) / len(rs)
    res["n_macro"] = len(est)
    return res


def wls_log_slope(a):
    """Recency-weighted (0.85^t) least-squares slope of ln(a+15)."""
    n = len(a)
    if n < 2:
        return 0.0
    ys = [math.log(v + 15.0) for v in a]
    ws = [0.85 ** (n - 1 - t) for t in range(n)]
    sw = sum(ws)
    mx = sum(w * t for w, t in zip(ws, range(n))) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    den = sum(w * (t - mx) ** 2 for w, t in zip(ws, range(n)))
    if den == 0:
        return 0.0
    return sum(w * (t - mx) * (y - my)
               for w, t, y in zip(ws, range(n), ys)) / den


def spearman(a):
    """Spearman correlation of the series against the time index."""
    n = len(a)
    if n < 3:
        return 0.0
    order = sorted(range(n), key=lambda i: (a[i], i))
    rank = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        r = 0.5 * (i + j)
        for k in range(i, j + 1):
            rank[order[k]] = r
        i = j + 1
    mr = (n - 1) / 2.0
    num = sum((rank[t] - mr) * (t - mr) for t in range(n))
    den = math.sqrt(sum((r - mr) ** 2 for r in rank) *
                    sum((t - mr) ** 2 for t in range(n)))
    return num / den if den else 0.0


def game_features(g, w):
    """Raw (pre-standardisation) features for one game."""
    d = [max(0, int(v)) for v in g.get("daily_visits") or []]
    if not d:
        d = [0]
    nd = len(d)
    age = max(1, int(g.get("days_since_release") or 1))
    # Active slice: the last L days, L capped by age and series length.
    L = min(age, 14, nd)
    a_raw = d[nd - L:]
    a = despike(a_raw) if w.get("despike", True) else list(a_raw)
    last_day = d[-1]
    last3 = avg(d[-3:])
    last7 = avg(d[-7:])
    visits = max(0, int(g.get("visits") or 0))
    gap = 100000 - visits
    req = gap / 30.0 if gap > 0 else 0.0
    rate = last7 / req if req > 0 else 0.0
    fbar = w.get("fbar", 0.0525)
    fav = (float(g.get("favorites") or 0) + 400.0 * fbar) / (visits + 400.0)
    fav = clamp(fav, 1e-6, 1 - 1e-6)
    u_fav = math.log(fav / (1.0 - fav))
    u_ses = math.log(max(0.0, float(g.get("avg_session_min") or 0)) + 1.0)
    # Shrinkage for short histories: slope is pulled toward 0 when L is
    # small (L=1 -> x1/3, L=14 -> x7/8), never zeroed or penalised.
    b_rob = wls_log_slope(a) * (L / (L + 2.0))
    g14 = ((avg(d[-7:]) + 1.0) / (avg(d[:7]) + 1.0)) if nd >= 14 else 0.0
    ma = avg(a)
    cv = ((sum((x - ma) ** 2 for x in a) / len(a)) ** 0.5 / ma) if ma else 0.0
    a1 = max(a[-7:]) if a else 0.0
    sp_fade = 0.8 * max(0.0, math.log((a1 + 15.0) / (a[-1] + 15.0)) - 0.25)
    return {
        "z_last": math.log(last_day + 1.0),
        "z_last3": math.log(last3 + 1.0),
        "b_rob": b_rob,
        "c_trend": spearman(a),
        "z_fav": u_fav,
        "z_ses": u_ses,
        "z_rate": math.log(rate + 0.01),
        "age_z": math.log(age),
        "growth14": g14,
        "cv": cv,
        "sp_fade": sp_fade,
        "L": L,
        "last_day": last_day,
    }


# ---------- logistic scoring ----------
def score_games(raws, w):
    """Standardise with weights mu/sigma, apply fitted betas, calibrate
    with (kappa, theta0). Returns {gid: (logit_cal, p)}."""
    mu = w.get("mu", {})
    sg = w.get("sigma", {})
    beta = w.get("beta", {})
    feats = w.get("feats") or ("z_last", "z_last3", "b_rob", "c_trend",
                               "z_fav", "z_ses", "z_rate", "age_z")
    b0 = float(beta.get("b0", 0.0))
    kap = float(w.get("kappa", 1.0))
    th0 = float(w.get("theta0", 0.0))
    out = {}
    for gid, f in raws.items():
        logit = b0
        for k in feats:
            m = float(mu.get(k, 0.0))
            s = float(sg.get(k, 1.0)) or 1.0
            logit += float(beta.get(k, 0.0)) * (f[k] - m) / s
        lc = kap * (logit - th0)
        out[gid] = (lc, sigmoid(lc))
    return out


# ---------- regime mixture ----------
def regime_posterior(macro, w=None):
    """Posterior (quiet, normal, viral) from platform drift (D, W).

    Gaussian-likelihood posterior over the per-regime (D, W) means
    fitted offline (weights regime_mu / regime_sd); falls back to
    the product-sigmoid when no means are fitted, and to the flat
    prior (0.40, 0.20, 0.40) when the macro signal is undefined or
    too thin. A 15% floor keeps the mixture from ever claiming a
    regime with full confidence."""
    d = macro["D"]
    n = macro["n_macro"]
    base = (0.40, 0.20, 0.40)
    if d is None or n < 40:
        return base
    w = w or {}
    wfrac = macro["W"]
    rmu = w.get("regime_mu")
    rsd = w.get("regime_sd")
    if rmu and rsd:
        sds = (max(float(rsd[0]), 1e-6), max(float(rsd[1]), 1e-6))
        ll = []
        for reg in REGIMES:
            mu_d, mu_w = rmu[reg]
            ll.append(-0.5 * (((d - mu_d) / sds[0]) ** 2 +
                              ((wfrac - mu_w) / sds[1]) ** 2))
        mx = max(ll)
        wt = [base[i] * math.exp(ll[i] - mx) for i in range(3)]
        tot = sum(wt)
        if tot > 0:
            return tuple(0.85 * (wt[i] / tot) + 0.15 * base[i]
                         for i in range(3))
        return base
    cq = float(w.get("regime_cq", -0.08))
    cv = float(w.get("regime_cv", 0.15))
    wq = float(w.get("regime_wq", 0.50))
    wv = float(w.get("regime_wv", 0.55))
    aq = sigmoid((cq - d) / 0.06) * sigmoid((wq - wfrac) / 0.10)
    av = sigmoid((d - cv) / 0.06) * sigmoid((wfrac - wv) / 0.10)
    an = (1.0 - aq) * (1.0 - av)
    tot = aq + an + av
    if tot <= 0:
        return base
    return tuple(0.85 * (aq / tot if i == 0 else an / tot if i == 1
                         else av / tot) + 0.15 * base[i] for i in range(3))


def prior_b(pi, n_elig):
    """Marginal P(B) over the regime mixture; drop B > n_elig."""
    pb = {}
    for r_i, reg in enumerate(REGIMES):
        for b, p in PRIOR_B[reg].items():
            if b <= n_elig:
                pb[b] = pb.get(b, 0.0) + pi[r_i] * p
    tot = sum(pb.values())
    if tot <= 0:
        return {}
    return {b: p / tot for b, p in pb.items()}


# ---------- J(k) list-length optimizer (ESP over top-10 patterns) ----------
def _esp(ws, bmax):
    """Elementary symmetric polynomials e_0..e_bmax over weights ws."""
    e = [0.0] * (bmax + 1)
    e[0] = 1.0
    for x in ws:
        for j in range(min(bmax, len(e) - 1), 0, -1):
            e[j] += x * e[j - 1]
    return e


def _dcg_den(m):
    return sum(1.0 / math.log2(i + 2) for i in range(m))


def choose_k(scored, pi, w):
    """scored: [(gid, logit_cal, p)] sorted by p desc, id asc.
    Pick k maximising J(k) = mean over bars of P(nDCG_k >= bar),
    marginalised over P(B); tie-break by E[nDCG], then shorter list."""
    n = len(scored)
    if n == 0:
        return 0
    m = min(10, n)
    smax = max(s for _, s, _ in scored)
    temp = float(w.get("temp", 1.0)) or 1.0
    ws_all = [math.exp((s - smax) / temp) for _, s, _ in scored]
    ws_top = ws_all[:m]
    ws_tail = ws_all[m:]
    pb = prior_b(pi, n)
    if not pb:
        return min(3, n)
    bmax = max(pb)
    e_all = _esp(ws_all, bmax)
    e_tail = _esp(ws_tail, bmax)
    pstar = max(p for _, _, p in scored)
    jdist = {}  # (B, k) -> [P(nDCG_k >= bar) for bar in BARS]
    ekacc = {k: 0.0 for k in range(1, m + 1)}
    den_cache = {(kk, bb): _dcg_den(min(10, max(kk, bb)))
                 for kk in range(1, m + 1) for bb in pb}
    for mask in range(1 << m):
        j = bin(mask).count("1")
        prod = 1.0
        for i in range(m):
            if mask >> i & 1:
                prod *= ws_top[i]
        if prod == 0.0:
            continue
        gains = [0.0] * (m + 1)
        g = 0.0
        for i in range(m):
            if mask >> i & 1:
                g += 1.0 / math.log2(i + 2)
            gains[i + 1] = g
        for B, pB in pb.items():
            if B < j or e_all[B] <= 0:
                continue
            rem = B - j
            if rem > len(e_tail) - 1 or e_tail[rem] <= 0:
                continue
            pr = prod * e_tail[rem] / e_all[B] * pB
            if pr <= 0:
                continue
            for k in range(1, m + 1):
                den = den_cache[(k, B)]
                ndcg = gains[k] / den if den else 0.0
                key = (B, k)
                d = jdist.get(key)
                if d is None:
                    d = [0.0, 0.0, 0.0]
                    jdist[key] = d
                for bi, bar in enumerate(BARS):
                    if ndcg >= bar - 1e-12:
                        d[bi] += pr
                ekacc[k] += pr * ndcg
    best = None  # (J, E[nDCG], -k, k)
    for k in range(0, m + 1):
        if k == 0:
            jk, ek = 0.0, 0.0
        else:
            jk = sum(sum(jdist.get((B, k), (0.0, 0.0, 0.0))) / 3.0
                     for B in pb)
            ek = ekacc.get(k, 0.0)
        cand = (jk, ek, -k, k)
        if best is None or cand[:3] > best[:3]:
            best = cand
    k = best[3] if best else min(3, n)
    # Guards: a singleton only when the top game is very likely (p* >= 0.80).
    if k == 1 and n >= 2 and pstar < 0.80:
        k = 2
    if w.get("clamp_k", True) and k > 0:
        mi = max(pi)
        reg = REGIMES[pi.index(mi)] if mi > 0 else "normal"
        lo, hi = {"quiet": (2, 4), "normal": (4, 8),
                  "viral": (8, 10)}[reg]
        if n == 1:
            k = 1
        elif k == 1 and pstar >= 0.80:
            k = 1
        else:
            k = min(max(k, lo), hi, n)
    return k


# ---------- empty-list gate ----------
def gate_empty(macro, raws, scored, w):
    """True -> output []. Default OFF; the structural veto overrides
    everything. Stage 1 is D + W only (forecast-ratio conditions were
    measured to fail on 12/12 practice weeks); Stage 2 is a distance
    in z=(D, W) to the reference no-breakout weeks."""
    if not w.get("gate_on", True):
        return False
    if not raws:
        return True
    d = macro["D"]
    if d is not None and d > float(w.get("mmed_veto", -0.02)):
        return False
    p1 = max((p for _, _, p in scored), default=0.0)
    if p1 >= float(w.get("p1_veto", 0.45)):
        return False
    # Stage 1: all must hold.
    if macro["n_macro"] < 40 or len(raws) < 3 or d is None:
        return False
    if d > float(w.get("d_gate", -0.10)):
        return False
    if macro["W"] > float(w.get("w_gate", 0.32)):
        return False
    # Stage 2: distance to reference snapshots.
    zrefs = w.get("zero_refs", [])
    brefs = w.get("br_refs", [])
    scale = w.get("ref_scale", [0.08, 0.10])
    if len(zrefs) < 2 or len(brefs) < 1:
        return False
    z = (d, macro["W"])

    def dist(a, b):
        return math.sqrt(sum(((x - y) / s) ** 2
                             for x, y, s in zip(a, b, scale)))

    dz = sorted(dist(z, r) for r in zrefs)
    d02 = dz[1]
    dp = min(dist(z, r) for r in brefs)
    if dp == 0:
        return False
    return d02 <= 0.75 * dp


# ---------- snapshot ranking ----------
def rank_snapshot(snap, w):
    games = snap.get("games") or []
    nd = len(games[0].get("daily_visits") or []) if games else 0
    elig = [g for g in games
            if isinstance(g.get("id"), str)
            and float(g.get("visits") or 0) < 25000]
    if not elig:
        return []
    macro = macro_features(games, nd)
    raws = {}
    for g in elig:
        try:
            raws[g["id"]] = game_features(g, w)
        except Exception:
            continue
    if not raws:
        return []
    scored_map = score_games(raws, w)
    scored = sorted(((gid, lc, p) for gid, (lc, p) in scored_map.items()),
                    key=lambda t: (-t[2], t[0]))
    if gate_empty(macro, raws, scored, w):
        return []
    pi = regime_posterior(macro, w)
    k = choose_k(scored, pi, w)
    return [gid for gid, _, _ in scored[:k]]


# ---------- entry point ----------
def discover_case_id(in_dir):
    """The grader stages exactly one <id>.in per run; find its id.
    Returns None unless there is exactly one *.in file."""
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except Exception:
        return None
    return names[0][:-3] if len(names) == 1 else None


def main(argv):
    in_dir = os.environ.get("UV_INPUT_DIR") or "/input"
    out_dir = os.environ.get("UV_OUTPUT_DIR") or "/output"
    # THE v2 FIX (v1 bug: required argv[1] and exited 2 without it,
    # while the grader always runs `python3 main.py` with no args):
    # with no argument, discover the case id from /input.
    cid = argv[1] if len(argv) >= 2 else discover_case_id(in_dir)
    if not cid:
        sys.stderr.write("usage: main.py <id>\n")
        return 2
    ranked = []
    try:
        with open(os.path.join(in_dir, cid + ".in"), "r",
                  encoding="utf-8") as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap, load_weights())
    except Exception:
        ranked = []
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, cid + ".out"), "w",
                  encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
