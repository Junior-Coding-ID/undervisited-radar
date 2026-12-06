#!/usr/bin/env python3
"""Undervisited Radar — Rank the Next Roblox Breakout (V4.1 OAAR-Lite, final: V4-A Huber-11).

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Python stdlib only, fully deterministic, no network.

Model: Weighted Huber Linear Regressor on clipped log future-to-gap margin
(y~ = max(-2, ln(max(1, visits30d - visits)/(100000 - visits)))), 11 V2R
features, Platt calibration for the none-gate veto + J(k) shortlist
optimizer, two-stage none-gate (frozen from V2R) + Gaussian regime mixture.
Weights + thresholds are baked in weights.json (refit on the 12 practice
weeks in the recorded build session). No case/game id is hardcoded.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.environ.get("UV_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("UV_OUTPUT_DIR", "/output")

DISC = [1.0 / math.log2(i + 1) for i in range(1, 11)]
PRIOR_B = {
    "quiet": {1: 0.15, 2: 0.30, 3: 0.30, 4: 0.20, 5: 0.05},
    "normal": {3: 0.05, 4: 0.18, 5: 0.18, 6: 0.18, 7: 0.18, 8: 0.18, 9: 0.05},
    "viral": {9: 0.025, 10: 0.025, 11: 0.11875, 12: 0.11875, 13: 0.11875,
              14: 0.11875, 15: 0.11875, 16: 0.11875, 17: 0.11875, 18: 0.11875},
}
KRANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (8, 10)}
STATIC_K = {"quiet": 3, "normal": 6, "viral": 10}
BASE_PI = {"quiet": 0.40, "normal": 0.20, "viral": 0.40}
FEAT21 = ["z_last", "z_last3", "b_rob", "c_trend", "z_fav", "z_ses", "z_rate",
          "age_z", "growth14", "cv", "sp_fade", "snap_z_last", "snap_z_stay",
          "b_rob_excess", "is_new_launch", "vel_per_age", "last_vs_peak",
          "growth_x_stay", "level_x_stay", "level_x_trend",
          "launch_x_snap_last"]


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def despike(a):
    """Winsorise spikes: a[t] > 2.5x median of (up to 2 neighbours each side)
    is replaced by 1.5x that median."""
    out = list(a)
    L = len(a)
    for t in range(L):
        neigh = a[max(0, t - 2):t] + a[t + 1:min(L, t + 3)]
        if not neigh:
            continue
        med = median(neigh)
        if med > 0 and a[t] > 2.5 * med:
            out[t] = 1.5 * med
    return out


def wls_slope(a):
    L = len(a)
    if L < 2:
        return 0.0
    y = [math.log(v + 15.0) for v in a]
    w = [0.85 ** (L - 1 - i) for i in range(L)]
    sw = sum(w)
    tw = sum(wi * i for i, wi in enumerate(w)) / sw
    yw = sum(wi * yi for wi, yi in zip(w, y)) / sw
    den = sum(wi * (i - tw) ** 2 for i, wi in enumerate(w))
    if den <= 0:
        return 0.0
    s = sum(wi * (i - tw) * (yi - yw) for i, (wi, yi) in enumerate(zip(w, y))) / den
    return s * L / (L + 2.0)


def _ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a):
    L = len(a)
    if L < 3:
        return 0.0
    ra = _ranks(a)
    rt = _ranks(list(range(L)))
    ma = sum(ra) / L
    mt = sum(rt) / L
    num = sum((ra[i] - ma) * (rt[i] - mt) for i in range(L))
    da = sum((x - ma) ** 2 for x in ra)
    dt = sum((x - mt) ** 2 for x in rt)
    den = math.sqrt(da * dt)
    return num / den if den > 0 else 0.0


def logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def base_feats(g, fbar):
    d = [float(v) for v in g["daily_visits"]]
    nd = len(d)
    days = int(g["days_since_release"])
    L = min(days, 14, nd)
    a_raw = d[nd - L:]
    a = despike(a_raw)
    visits = float(g["visits"])
    fav = float(g["favorites"])
    last_day = d[-1]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    gap = 100000.0 - visits
    req = gap / 30.0 if gap > 0 else 1.0
    rate_ratio = last7 / req if req > 0 else 0.0
    fav_eb = (fav + 400.0 * fbar) / (visits + 400.0)
    b = wls_slope(a)
    ct = spearman(a)
    mu_a = sum(a) / len(a) if a else 0.0
    var_a = sum((v - mu_a) ** 2 for v in a) / len(a) if a else 0.0
    cv = (math.sqrt(var_a) / mu_a) if mu_a > 0 else 0.0
    sp_fade = 0.8 * max(0.0, math.log((a[0] + 15.0) / (a[-1] + 15.0)) - 0.25) if L >= 2 else 0.0
    # growth14: FULL-WINDOW ratio mean(d[-7:])/mean(d[:7]) on raw counts.
    fw_first = sum(d[:7]) / 7.0
    fw_last = sum(d[-7:]) / 7.0
    growth14 = (fw_last / fw_first) if fw_first > 0 else 1.0
    vel = math.log(visits / max(1, days)) + 1.0
    last_vs_peak = 0.5 if L == 1 else max(0.0, last_day) / (max(a_raw) + 1.0)
    return {
        "L": L, "nd": nd, "days": days, "visits": visits,
        "u_last": math.log(last_day + 1.0),
        "u_last3": math.log(last3 + 1.0),
        "b_rob": b, "c_trend": ct,
        "u_fav": logit(fav_eb),
        "u_ses": math.log(float(g["avg_session_min"]) + 1.0),
        "u_rate": math.log(rate_ratio + 0.01),
        "u_age": math.log(max(1, days)),
        "growth14": growth14, "cv": cv, "sp_fade": sp_fade,
        "x_last": math.log(max(0.0, last_day) + 1.0),
        "vel": vel, "last_vs_peak": last_vs_peak,
        "is_new_launch": 1.0 if days <= 4 else 0.0,
        "last_day": last_day,
    }


def macro_feats(snap):
    games = snap["games"]
    try:
        nd0 = len(games[0]["daily_visits"]) if games else 0
    except Exception:
        nd0 = 0
    if nd0 != 14:
        return None, None, 0, 0.0
    rs = []
    for g in games:
        try:
            d = g["daily_visits"]
            days = int(g["days_since_release"])
        except Exception:
            continue
        if days >= 14 and sum(d[:7]) >= 70:
            rs.append(math.log((sum(d[7:14]) + 10.0) / (sum(d[0:7]) + 10.0)))
    if len(rs) < 10:
        rs = []
        for g in games:
            try:
                d = g["daily_visits"]
                days = int(g["days_since_release"])
            except Exception:
                continue
            if days >= 14 and sum(d[:7]) >= 10:
                rs.append(math.log((sum(d[7:14]) + 10.0) / (sum(d[0:7]) + 10.0)))
    if not rs:
        return None, None, 0, 0.0
    D = median(rs)
    W = sum(1 for r in rs if r > 0.04) / len(rs)
    return D, W, len(rs), D / 7.0


def assemble_week(snap, W):
    """Return (ids, X standardised, scores need weights) for eligible games.
    A single malformed game is skipped instead of killing the snapshot."""
    elig = []
    for g in snap["games"]:
        try:
            if float(g["visits"]) < 25000:
                elig.append(g)
        except Exception:
            continue
    bases = []
    kept = []
    for g in elig:
        try:
            bases.append(base_feats(g, W["fbar"]))
        except Exception:
            continue
        kept.append(g)
    elig = kept
    mu0, sg0 = W["mu0"], W["sg0"]

    def z(v, k):
        s = sg0[k]
        return (v - mu0[k]) / (s if s > 1e-12 else 1.0)

    zs = []
    for b in bases:
        zs.append({
            "z_last": z(b["u_last"], "u_last"), "z_last3": z(b["u_last3"], "u_last3"),
            "z_fav": z(b["u_fav"], "u_fav"), "z_ses": z(b["u_ses"], "u_ses"),
            "z_rate": z(b["u_rate"], "u_rate"), "age_z": z(b["u_age"], "u_age"),
            "vel": z(b["vel"], "vel"),
        })
    xs = [b["x_last"] for b in bases]
    qs = [t["z_fav"] + 0.5 * t["z_ses"] for t in zs]
    n = len(elig)

    def snap_z(vals):
        if n < 3:
            return [0.0] * n
        med = median(vals)
        mad = median([abs(v - med) for v in vals])
        if mad <= 0:
            return [0.0] * n
        return [max(-3.0, min(3.0, (v - med) / (1.4826 * mad))) for v in vals]

    sz_last = snap_z(xs)
    sz_stay = snap_z(qs)
    D, Wm, nm, dp = macro_feats(snap)
    rows = []
    for i, b in enumerate(bases):
        t = zs[i]
        if b["L"] == 1:
            brob_ex = 0.0
        elif b["nd"] == 14 and nm >= 10:
            brob_ex = b["b_rob"] - dp
        else:
            brob_ex = b["b_rob"]
        q = t["z_fav"] + 0.5 * t["z_ses"]
        raw = [t["z_last"], t["z_last3"], b["b_rob"], b["c_trend"], t["z_fav"],
               t["z_ses"], t["z_rate"], t["age_z"], b["growth14"], b["cv"],
               b["sp_fade"], sz_last[i], sz_stay[i], brob_ex,
               b["is_new_launch"], t["vel"], b["last_vs_peak"],
               max(-1.0, min(1.0, b["b_rob"])) * q,
               t["z_last"] * q, t["z_last"] * b["c_trend"],
               b["is_new_launch"] * sz_last[i]]
        rows.append([(v - W["mu21"][j]) / (W["sg21"][j] if W["sg21"][j] > 1e-12 else 1.0)
                     for j, v in enumerate(raw)])
    return [g["id"] for g in elig], rows, (D, Wm, nm)


def _gauss(x, mu, sg):
    return math.exp(-0.5 * ((x - mu) / sg) ** 2) / (sg * math.sqrt(2 * math.pi))


def regime_posterior(D, Wm, nmacro, reg):
    if D is None or nmacro < 40:
        return dict(BASE_PI)
    lik = {}
    for r in ("quiet", "normal", "viral"):
        mD, sD, mW, sW = reg[r]
        lik[r] = _gauss(D, mD, sD) * _gauss(Wm, mW, sW)
    tot = sum(lik.values())
    if tot <= 0:
        return dict(BASE_PI)
    return {r: 0.85 * (lik[r] / tot) + 0.15 * BASE_PI[r] for r in lik}


def gate_empty(D, Wm, nmacro, nelig, p1, tau_p1, refs_none, refs_br):
    """Two-stage none-gate (frozen from V2R). True iff answer must be []."""
    if D is not None and D > -0.02:
        return False
    if p1 is not None and p1 >= tau_p1:
        return False
    if D is None or nmacro < 40 or nelig < 3:
        return False
    if not (D <= -0.10 and Wm <= 0.32):
        return False
    if len(refs_none) < 2 or not refs_br:
        return False

    def sd(Da, Wa, Db, Wb):
        return math.hypot((Da - Db) / 0.02, (Wa - Wb) / 0.05)

    dn = sorted(sd(D, Wm, a, b) for a, b in refs_none)
    d02 = dn[1]
    dplus = min(sd(D, Wm, a, b) for a, b in refs_br)
    return d02 <= 0.75 * dplus


def choose_k(probs, pi):
    """J(k): enumerate 2^k breakout patterns on top-k; J(k) = mean over bars
    {0.2,0.4,0.6} of P(nDCG>=bar), marginalised over regime posterior pi
    and prior-B (conditioned on B >= hits in top-k)."""
    n = len(probs)
    if n == 0:
        return 0
    if n == 1:
        return 1
    if max(probs) < 1e-9:
        mr = max(pi, key=lambda r: pi[r])
        return min(STATIC_K[mr], n)
    best = None
    for k in range(2, min(10, n) + 1):
        J = 0.0
        End = 0.0
        for r, pir in pi.items():
            lo, hi = KRANGE[r]
            if not (lo <= k <= hi):
                continue
            tot_w = 0.0
            pb_hit = {b: 0.0 for b in (0.2, 0.4, 0.6)}
            e_nd = 0.0
            for mask in range(1 << k):
                wp = 1.0
                gain = 0.0
                m = 0
                for i in range(k):
                    if (mask >> i) & 1:
                        wp *= probs[i]
                        gain += DISC[i]
                        m += 1
                    else:
                        wp *= (1.0 - probs[i])
                if wp <= 0:
                    continue
                for B, pb in PRIOR_B[r].items():
                    if B < m:
                        continue
                    den = sum(DISC[:max(k, min(B, 10))])
                    s = gain / den if den > 0 else 0.0
                    w = wp * pb
                    tot_w += w
                    for b in pb_hit:
                        if s >= b:
                            pb_hit[b] += w
                    e_nd += w * s
            if tot_w > 0:
                J += pir * (sum(pb_hit.values()) / 3.0 / tot_w)
                End += pir * (e_nd / tot_w)
        cand = (J, End, -k)
        if best is None or cand > best[0]:
            best = (cand, k)
    return best[1] if best else min(3, n)


# ---------------- scorer + ranking ----------------

def tree_apply(tree, x):
    while tree[0] == "split":
        _, j, thr, left, right = tree
        tree = left if x[j] <= thr else right
    return tree[1]


def score_rows(X, W):
    """Raw ranking score per eligible game (monotone in breakout chance)."""
    nfeat = W["nfeat"]
    if "trees" in W:
        init = W["gbdt_init"]
        lr = W["gbdt_lr"]
        out = []
        for row in X:
            s = init
            for tree in W["trees"]:
                s += lr * tree_apply(tree, row[:nfeat])
            out.append(s)
        return out
    w = W["w"]
    b0 = W["b0"]
    return [sum(wi * xi for wi, xi in zip(w, row[:nfeat])) + b0 for row in X]


def load_weights():
    with open(os.path.join(HERE, "weights.json")) as f:
        return json.load(f)


def rank_snapshot(snap, W):
    try:
        ids, X, (D, Wm, nm) = assemble_week(snap, W)
    except Exception:
        return []
    if not ids:
        return []
    try:
        scores = score_rows(X, W)
    except Exception:
        return []
    kappa = W["kappa"]
    theta0 = W["theta0"]
    p = [sigmoid(kappa * s + theta0) for s in scores]
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    srt_ids = [ids[i] for i in order]
    srt_p = [p[i] for i in order]
    p1 = srt_p[0] if srt_p else 0.0
    if gate_empty(D, Wm, nm, len(ids), p1, W["tau_p1"],
                  W["refs_none"], W["refs_br"]):
        return []
    pi = regime_posterior(D, Wm, nm, W["reg"])
    k = choose_k(srt_p[:10], pi)
    k = min(k, len(srt_ids))
    return srt_ids[:k]


def discover_case_id():
    try:
        names = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".in"))
    except Exception:
        return None
    if len(names) != 1:
        return None
    return names[0][:-3]


def main(argv):
    try:
        W = load_weights()
    except Exception:
        W = None
    if len(argv) > 1:
        cid = argv[1]
    else:
        cid = discover_case_id()
    if cid is None:
        return 2
    out_path = os.path.join(OUTPUT_DIR, cid + ".out")
    ranked = []
    if W is not None:
        try:
            with open(os.path.join(INPUT_DIR, cid + ".in")) as f:
                snap = json.load(f)
            ranked = rank_snapshot(snap, W)
        except Exception:
            ranked = []
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
    except Exception:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
