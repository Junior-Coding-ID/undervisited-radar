#!/usr/bin/env python3
"""Undervisited Radar v2 — rank the next Roblox breakout (make.fun).

Contract (kit RULES.txt): the grader runs `python3 main.py` with NO
arguments, stdin closed, one case staged as the only file in /input.
So this program discovers the case id itself: if argv carries an id it
is used; otherwise the single *.in file inside /input names the case.
It reads /input/<id>.in and writes /output/<id>.out as one line of JSON
{"ranked": [...]} — at most 10 eligible game ids (visits < 25000).

Model (fitted offline, constants in weights.json, stdlib only):
logistic regression over level/trend features computed on a despiked
14-day series, a continuous regime mixture for the list length, a J(k)
optimizer that maximises P(nDCG >= bar) over the three hidden bars,
and a two-stage empty-list gate with a structural veto. Fully
deterministic: no randomness, no network, no clock.
Env overrides exist only for local testing: UV_INPUT_DIR,
UV_OUTPUT_DIR, UV_WEIGHTS_PATH.
"""
import json
import math
import os
import sys

FEATURES = ("z_last", "z_last3", "b_rob", "c_trend", "z_fav", "z_ses",
            "z_rate", "age_z")
BARS = (0.2, 0.4, 0.6)
REGIMES = ("quiet", "normal", "viral")
# P(B = number of breakouts) per latent regime, from the design doc.
B_PRIOR = {
    "quiet": {1: 0.15, 2: 0.30, 3: 0.30, 4: 0.20, 5: 0.05},
    "normal": {1: 0.02, 2: 0.02, 3: 0.03, 4: 0.18, 5: 0.18, 6: 0.18,
               7: 0.18, 8: 0.18, 9: 0.02, 10: 0.01},
    "viral": {9: 0.025, 10: 0.025, 11: 0.11875, 12: 0.11875,
              13: 0.11875, 14: 0.11875, 15: 0.11875, 16: 0.11875,
              17: 0.11875, 18: 0.11875},
}
# Static list-length fallbacks per regime (MAP regime only as fallback).
K_FALLBACK = {"quiet": 3, "normal": 6, "viral": 10}
K_RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (8, 10)}


def sigmoid(x):
    if x >= 700:
        return 1.0
    if x <= -700:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def avg(xs):
    return sum(xs) / len(xs) if xs else 0.0


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def load_weights():
    path = os.environ.get("UV_WEIGHTS_PATH") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "weights.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


# ---------------------------------------------------------------- despike
def despike(series):
    """Winsorise isolated spikes, then cap a last-day edge spike.

    Interior: a day is capped at 1.5x the median of its neighbours when
    it exceeds 2.5x that median and both sides sit below 60% of it.
    Edge: the last day is capped the same way when it exceeds 2.5x the
    median of the previous three days and the run-up was flat.
    """
    n = len(series)
    if n < 3:
        return list(series)
    out = list(series)
    for t in range(1, n - 1):
        neigh = series[max(0, t - 2):t] + series[t + 1:t + 3]
        if not neigh:
            continue
        m = med(neigh)
        left = med(series[max(0, t - 2):t])
        right = med(series[t + 1:t + 3])
        ratio = (series[t] + 5.0) / (m + 5.0)
        if ratio > 2.5 and left < 0.6 * series[t] and right < 0.6 * series[t]:
            out[t] = min(series[t], 1.5 * m)
    if n >= 4:
        prev3 = med(out[-4:-1])
        e = (out[-1] + 5.0) / (prev3 + 5.0)
        if n >= 7:
            prevprev3 = med(out[-7:-4])
            hpre = math.log((prev3 + 5.0) / (prevprev3 + 5.0))
            is_edge = e > 2.5 and hpre < 0.15
        else:
            is_edge = e > 2.5
        if is_edge:
            out[-1] = min(out[-1], 1.5 * prev3)
    return out


# ------------------------------------------------------- platform features
def platform_stats(games, n_days):
    """Median log-growth of mature games (D), share growing (W), count.

    Mature = days_since_release >= 14 and sum(first 7 days) >= 70,
    falling back to >= 10 when fewer than 10 such games exist.
    Undefined (None) when the snapshot has fewer than 14 days.
    """
    stats = {"D": None, "W": None, "M_up": None, "n_macro": 0}
    if n_days != 14:
        return stats
    mature = [g for g in games
              if g.get("days_since_release", 0) >= 14
              and sum(g["daily_visits"][:7]) >= 70]
    if len(mature) < 10:
        mature = [g for g in games
                  if g.get("days_since_release", 0) >= 14
                  and sum(g["daily_visits"][:7]) >= 10]
    if not mature:
        return stats
    growths = []
    for g in mature:
        d = g["daily_visits"]
        growths.append(math.log((sum(d[7:14]) + 10.0) / (sum(d[:7]) + 10.0)))
    stats["D"] = med(growths)
    stats["W"] = sum(1 for r in growths if r > 0.04) / len(growths)
    stats["M_up"] = sum(1 for r in growths if r > 0) / len(growths)
    stats["n_macro"] = len(mature)
    return stats


def wls_slope(series):
    """Weighted least-squares slope of log(series+15) vs time.

    Recency weights 0.85**(L-1-t); returns 0 for a 1-point series.
    """
    L = len(series)
    if L < 2:
        return 0.0
    ys = [math.log(v + 15.0) for v in series]
    ws = [0.85 ** (L - 1 - t) for t in range(L)]
    sw = sum(ws)
    mx = sum(w * t for w, t in zip(ws, range(L))) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    den = sum(w * (t - mx) ** 2 for w, t in zip(ws, range(L)))
    if den == 0:
        return 0.0
    return sum(w * (t - mx) * (y - my)
               for w, t, y in zip(ws, range(L), ys)) / den


def spearman_corr(series):
    """Spearman rank correlation of the series against the time index."""
    n = len(series)
    if n < 3:
        return 0.0
    order = sorted(range(n), key=lambda i: (series[i], i))
    rank = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and series[order[j + 1]] == series[order[i]]:
            j += 1
        r = 0.5 * (i + j)
        for k in range(i, j + 1):
            rank[order[k]] = r
        i = j + 1
    mid = (n - 1) / 2.0
    num = sum((rank[t] - mid) * (t - mid) for t in range(n))
    den = math.sqrt(sum((r - mid) ** 2 for r in rank) *
                    sum((t - mid) ** 2 for t in range(n)))
    return num / den if den else 0.0


def game_features(game, w):
    """Raw (pre-standardisation) features for one game."""
    raw = [max(0, int(v)) for v in game.get("daily_visits") or []]
    if not raw:
        raw = [0]
    nd = len(raw)
    age = max(1, int(game.get("days_since_release") or 1))
    L = min(age, 14, nd)
    active_raw = raw[nd - L:]
    active = despike(active_raw) if w.get("despike", True) else list(active_raw)
    last_day = raw[-1]
    last3 = avg(raw[-3:])
    last7 = avg(raw[-7:])
    visits = max(0, int(game.get("visits") or 0))
    gap = 100000 - visits
    req = gap / 30.0 if gap > 0 else 0.0
    rate = last7 / req if req > 0 else 0.0
    fbar = w.get("fbar", 0.0525)
    fav = (float(game.get("favorites") or 0) + 400.0 * fbar) / (visits + 400.0)
    fav = clamp(fav, 1e-6, 1 - 1e-6)
    u_fav = math.log(fav / (1.0 - fav))
    u_ses = math.log(max(0.0, float(game.get("avg_session_min") or 0)) + 1.0)
    slope = wls_slope(active) * (L / (L + 2.0))  # shrinkage for young games
    g14 = ((avg(raw[-7:]) + 1.0) / (avg(raw[:7]) + 1.0)) if nd >= 14 else 0.0
    m_active = avg(active)
    if m_active:
        var = sum((x - m_active) ** 2 for x in active) / len(active)
        cv = math.sqrt(var) / m_active
    else:
        cv = 0.0
    peak7 = max(active[-7:]) if active else 0.0
    sp_fade = 0.8 * max(0.0, math.log((peak7 + 15.0) / (active[-1] + 15.0)) - 0.25)
    return {
        "z_last": math.log(last_day + 1.0),
        "z_last3": math.log(last3 + 1.0),
        "b_rob": slope,
        "c_trend": spearman_corr(active),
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


# ------------------------------------------------------------------ scoring
def score_all(feat_map, w):
    """Standardise + logistic regression -> {gid: (calibrated logit, p)}."""
    mu = w.get("mu", {})
    sg = w.get("sigma", {})
    beta = w.get("beta", {})
    feats = w.get("feats") or FEATURES
    b0 = float(beta.get("b0", 0.0))
    kappa = float(w.get("kappa", 1.0))
    theta0 = float(w.get("theta0", 0.0))
    out = {}
    for gid, f in feat_map.items():
        logit = b0
        for k in feats:
            m = float(mu.get(k, 0.0))
            s = float(sg.get(k, 1.0)) or 1.0
            logit += float(beta.get(k, 0.0)) * (f[k] - m) / s
        lc = kappa * (logit - theta0)
        out[gid] = (lc, sigmoid(lc))
    return out


# ------------------------------------------------------------- regime mix
def regime_posterior(stats, w=None):
    """Posterior P(quiet, normal, viral) from platform stats D and W.

    Gaussian-likelihood posterior over per-regime (D, W) means when the
    weights carry them; otherwise the sigmoid form. Floored 15% toward
    the base prior; base prior when D is undefined or too few games.
    """
    d = stats["D"]
    n = stats["n_macro"]
    base = (0.40, 0.20, 0.40)
    if d is None or n < 40:
        return base
    w = w or {}
    wfrac = stats["W"]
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
    shares = (aq / tot, an / tot, av / tot)
    return tuple(0.85 * shares[i] + 0.15 * base[i] for i in range(3))


def marginal_b(pi, n_elig):
    """P(B) marginalised over the regime mixture; B > n_elig dropped."""
    pb = {}
    for i, reg in enumerate(REGIMES):
        for b, p in B_PRIOR[reg].items():
            if b <= n_elig:
                pb[b] = pb.get(b, 0.0) + pi[i] * p
    tot = sum(pb.values())
    if tot <= 0:
        return {}
    return {b: p / tot for b, p in pb.items()}


# ------------------------------------------------------------ J(k) optimizer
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
    """Best list length k in 0..min(10, N) for p-sorted `scored`.

    J(k) = mean over bars {0.2,0.4,0.6} of P(nDCG_k >= bar), marginalised
    over P(B); tie-break by E[nDCG], then shorter list. Enumerates all
    2^m top patterns with ESP over the tail for the remaining picks.
    """
    n = len(scored)
    if n == 0:
        return 0
    m = min(10, n)
    smax = max(s for _, s, _ in scored)
    temp = float(w.get("temp", 1.0)) or 1.0
    ws_all = [math.exp((s - smax) / temp) for _, s, _ in scored]
    ws_top = ws_all[:m]
    ws_tail = ws_all[m:]
    pb = marginal_b(pi, n)
    if not pb:
        return min(3, n)
    bmax = max(pb)
    e_all = _esp(ws_all, bmax)
    e_tail = _esp(ws_tail, bmax)
    pstar = max(p for _, _, p in scored)
    jdist = {}  # (B, k) -> [P(nDCG_k >= bar) for each bar]
    ekacc = {k: 0.0 for k in range(1, m + 1)}  # E[nDCG_k]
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
            jk = 0.0
            for B in pb:
                d = jdist.get((B, k), (0.0, 0.0, 0.0))
                jk += sum(d) / 3.0
            ek = ekacc.get(k, 0.0)
        cand = (jk, ek, -k, k)
        if best is None or cand[:3] > best[:3]:
            best = cand
    k = best[3] if best else min(3, n)
    # Guards: a singleton needs a very confident top pick.
    if k == 1 and n >= 2 and pstar < 0.80:
        k = 2
    if w.get("clamp_k", True) and k > 0:
        mi = max(pi)
        reg = REGIMES[pi.index(mi)] if mi > 0 else "normal"
        lo, hi = K_RANGE[reg]
        if n == 1:
            k = 1
        elif k == 1 and pstar >= 0.80:
            k = 1
        else:
            k = min(max(k, lo), hi, n)
    return k


# ------------------------------------------------------------ empty-list gate
def gate_empty(stats, feat_map, scored, w):
    """True -> output []. Default OFF; the vetoes override everything.

    Stage 1 (all must hold): >= 40 mature games, >= 3 eligible games,
    D <= d_gate and W <= w_gate. Stage 2: the (D, W) point must sit at
    least 25% closer to a reference none-week than to any breakout week
    (distance scaled by ref_scale). Veto: D > mmed_veto or top p >=
    p1_veto -> never empty.
    """
    if not w.get("gate_on", True):
        return False
    if not feat_map:
        return True
    d = stats["D"]
    if d is not None and d > float(w.get("mmed_veto", -0.02)):
        return False
    p1 = max((p for _, _, p in scored), default=0.0)
    if p1 >= float(w.get("p1_veto", 0.45)):
        return False
    if stats["n_macro"] < 40 or len(feat_map) < 3 or d is None:
        return False
    if d > float(w.get("d_gate", -0.10)):
        return False
    if stats["W"] > float(w.get("w_gate", 0.32)):
        return False
    zrefs = w.get("zero_refs", [])
    brefs = w.get("br_refs", [])
    scale = w.get("ref_scale", [0.08, 0.10])
    if len(zrefs) < 2 or len(brefs) < 1:
        return False
    z = (d, stats["W"])

    def dist(a, b):
        return math.sqrt(sum(((x - y) / s) ** 2
                             for x, y, s in zip(a, b, scale)))

    dz = sorted(dist(z, r) for r in zrefs)
    d02 = dz[1]
    dp = min(dist(z, r) for r in brefs)
    if dp == 0:
        return False
    return d02 <= 0.75 * dp


# ------------------------------------------------------------ ranking driver
def rank_snapshot(snap, w):
    """Rank one snapshot -> list of game ids (possibly empty)."""
    games = snap.get("games") or []
    nd = len(games[0].get("daily_visits") or []) if games else 0
    elig = [g for g in games
            if isinstance(g.get("id"), str)
            and float(g.get("visits") or 0) < 25000]
    if not elig:
        return []
    stats = platform_stats(games, nd)
    feat_map = {}
    for g in elig:
        try:
            feat_map[g["id"]] = game_features(g, w)
        except Exception:
            continue
    if not feat_map:
        return []
    scored_map = score_all(feat_map, w)
    scored = sorted(((gid, lc, p) for gid, (lc, p) in scored_map.items()),
                    key=lambda t: (-t[2], t[0]))
    if gate_empty(stats, feat_map, scored, w):
        return []
    pi = regime_posterior(stats, w)
    k = choose_k(scored, pi, w)
    return [gid for gid, _, _ in scored[:k]]


def discover_case_id(in_dir):
    """Case id from the single *.in file in the input dir (server mode).

    The grader stages exactly one case per run, so exactly one *.in
    file names the case. Returns None unless there is exactly one.
    """
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except Exception:
        return None
    if len(names) != 1:
        return None
    return names[0][:-3]


def main(argv):
    in_dir = os.environ.get("UV_INPUT_DIR") or "/input"
    out_dir = os.environ.get("UV_OUTPUT_DIR") or "/output"
    # Server mode (no argv): discover the case id from /input.
    # Argument mode (local harness): argv[1] overrides.
    cid = argv[1] if len(argv) >= 2 else discover_case_id(in_dir)
    if not cid:
        sys.stderr.write("usage: main.py <id>\n")
        return 2
    ranked = []
    try:
        with open(os.path.join(in_dir, cid + ".in"), "r",
                  encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap, load_weights())
    except Exception:
        ranked = []
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, cid + ".out"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
