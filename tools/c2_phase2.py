"""C2 phase 2 analysis (pre-specified in the analysis plan).

    python -m tools.c2_phase2 [--dir c2/phase2] [--phase1 c2/raw.jsonl] [--boot 1000]

Gates: 0 (reproduction), N (target measurement noise, block bootstrap), A (operating point).
Exploratory: B (labels needed to select), C (hyperparameters, feature importance, attack families).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from lono.common import cache_dir, load_exp, time_blocks
from lono.features import feature_names
from tools.c2_check import FAMILIES, configs, spearman_ci

MAX_FPR = 0.01
DECIDE = ["unsw", "ton"]
NBLK = 20


def mcclish(pa):
    lo, hi = 0.5 * MAX_FPR ** 2, MAX_FPR
    return 0.5 * (1 + (pa - lo) / (hi - lo))


def tpr_of(p):
    return ((p / 0.5 - 1) * (MAX_FPR - 0.5 * MAX_FPR ** 2) + 0.5 * MAX_FPR ** 2) / MAX_FPR


_trapz = getattr(np, "trapezoid", None) or np.trapz


def _pauc_curve(f, t):
    k = int(np.searchsorted(f, MAX_FPR, side="right"))
    if k >= len(f):
        return None
    x0, x1, y0, y1 = f[k - 1], f[k], t[k - 1], t[k]
    yi = y0 + (y1 - y0) * (MAX_FPR - x0) / (x1 - x0) if x1 > x0 else y1
    return mcclish(_trapz(np.r_[t[:k], yi], np.r_[f[:k], MAX_FPR]))


def fast_pauc(y, s):
    """Unweighted McClish pAUC@MAX_FPR, ties handled like sklearn."""
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    P, N = int(y.sum()), int(len(y) - y.sum())
    if P == 0 or N == 0:
        return float("nan")
    tp = np.r_[0, np.cumsum(y)[ends]] / P
    fp = np.r_[0, np.cumsum(1 - y)[ends]] / N
    return float(_pauc_curve(fp, tp))


class FastPauc:
    """Weighted pAUC@MAX_FPR (McClish) for one score vector, weights constant within time blocks."""

    def __init__(self, s, y, blk, nblk, frac=0.06):
        self.args = (s, y, blk, nblk)
        self._full = None
        o = np.argsort(-s, kind="stable")
        s, y, blk = s[o], y[o], blk[o]
        self.P_b = np.bincount(blk[y == 1], minlength=nblk).astype(float)
        self.N_b = np.bincount(blk[y == 0], minlength=nblk).astype(float)
        # prefix holding the top 6% of negatives (weighted 1% FPR stays inside it unless weights are extreme)
        cneg = np.cumsum(y == 0)
        L = int(np.searchsorted(cneg, max(1, int(frac * cneg[-1])), side="right"))
        L = min(len(s), max(L, 1))
        self.full = L >= len(s)
        s, y, blk = s[:L], y[:L], blk[:L]
        last = np.r_[s[1:] != s[:-1], True]  # end of each tie group
        self.ends = np.flatnonzero(last)
        self.pos = (y == 1)
        self.blk = blk

    def __call__(self, W):
        """W: (B, nblk) block weights -> (B,) McClish pAUC."""
        Pw = W @ self.P_b
        Nw = W @ self.N_b
        w = W[:, self.blk]
        tp = np.cumsum(w * self.pos, axis=1)[:, self.ends] / Pw[:, None]
        fp = np.cumsum(w * ~self.pos, axis=1)[:, self.ends] / Nw[:, None]
        B = W.shape[0]
        tp = np.hstack([np.zeros((B, 1)), tp])
        fp = np.hstack([np.zeros((B, 1)), fp])
        out = np.empty(B)
        for i in range(B):
            v = _pauc_curve(fp[i], tp[i])
            if v is None:  # weighted 1% FPR falls outside the prefix: redo this draw on the full arrays
                if self._full is None:
                    self._full = FastPauc(*self.args, frac=1.01)
                v = self._full(W[i:i + 1])[0]
            out[i] = v
        return out


def load_rows(path):
    R = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if "error" not in r:
            R[(r["cfg"], tuple(sorted(r["train"])))] = r
    return R


def table(R, cfgs, nets, T):
    S = [n for n in nets if n != T]
    recs = []
    for c in cfgs:
        u, ua = [], []
        for v in S:
            r = R[(c["id"], tuple(sorted(x for x in S if x != v)))]["res"]
            u += r[f"loso:{v}"]
            ua += r[f"loso_auc:{v}"]
        f = R[(c["id"], tuple(sorted(S)))]
        rr = f["res"]
        recs.append({"cfg": c["id"], "family": c["family"], "params": c["params"],
                     "loso": float(np.nanmean(u)), "loso_auc": float(np.nanmean(ua)),
                     "target": rr[f"target:{T}"], "target_auc": rr[f"target_auc:{T}"],
                     "tpr05": rr[f"target_tpr05:{T}"], "fpr05": rr[f"target_fpr05:{T}"], "f105": rr[f"target_f105:{T}"],
                     "importance": f.get("importance")})
    return recs


def delta_ci(a1, b1, a2, b2, n_boot=2000):
    """rho(a1,b1) - rho(a2,b2), paired bootstrap over configs."""
    a1, b1, a2, b2 = map(np.asarray, (a1, b1, a2, b2))
    d0 = stats.spearmanr(a1, b1).correlation - stats.spearmanr(a2, b2).correlation
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a1), len(a1))
        d = stats.spearmanr(a1[i], b1[i]).correlation - stats.spearmanr(a2[i], b2[i]).correlation
        if np.isfinite(d):
            bs.append(d)
    return float(d0), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def pauc(y, s):
    return float(roc_auc_score(y, s, max_fpr=MAX_FPR)) if len(np.unique(y)) == 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="c2/phase2")
    ap.add_argument("--phase1", default="c2/raw.jsonl")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--breps", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None, help="configs per family (testing only)")
    a = ap.parse_args()
    d = Path(a.dir)
    cfg = load_exp()
    nets = list(cfg["networks"])
    cfgs = configs()
    if a.limit:
        seen = {}
        cfgs = [c for c in cfgs if seen.setdefault(c["family"], []).append(c) or len(seen[c["family"]]) <= a.limit]
    R = load_rows(d / "raw.jsonl")
    R1 = load_rows(a.phase1)
    fnames = feature_names(cfg.get("include_ttl", False))
    rep = {}
    L = ["# C2 phase 2 (pre-specified in the analysis plan)", ""]

    # ---- Gate 0: reproduction
    mx, n = 0.0, 0
    for k, r1 in R1.items():
        r2 = R.get(k)
        if r2 is None:
            if not a.limit:
                mx = float("inf")
            continue
        for key, v in r1["res"].items():
            v1 = v if isinstance(v, list) else [v]
            v2 = r2["res"][key]
            v2 = v2 if isinstance(v2, list) else [v2]
            for x, y in zip(v1, v2):
                if np.isfinite(x) or np.isfinite(y):
                    mx = max(mx, abs(x - y))
                    n += 1
    g0 = mx <= 1e-6
    rep["gate0"] = {"pass": g0, "max_abs_diff": mx, "n": n}
    L += [f"## Gate 0 reproduction: {'PASS' if g0 else 'FAIL'} (max |diff| {mx:.2e} over {n} values)", ""]

    tabs = {T: table(R, cfgs, nets, T) for T in nets}

    # ---- Gate A: operating point
    L += ["## Gate A: operating point (rho with full ROC-AUC vs with pAUC@1%)", "",
          "| target | rho pAUC (LOSO vs target) | rho ROC-AUC [95% CI] | Delta = rhoAUC - rhopAUC [95% CI] | rho LOSO-pAUC vs target-AUC | target ROC-AUC p10/p50/p90 | configs with target AUC < 0.5 |",
          "|---|---|---|---|---|---|---|"]
    rep["A"] = {}
    for T in nets:
        t = tabs[T]
        lo = [x["loso"] for x in t]; tg = [x["target"] for x in t]
        la = [x["loso_auc"] for x in t]; ta = [x["target_auc"] for x in t]
        rp = spearman_ci(lo, tg); ra = spearman_ci(la, ta)
        dl = delta_ci(la, ta, lo, tg)
        mix = stats.spearmanr(lo, ta).correlation
        q = np.quantile(ta, [0.1, 0.5, 0.9])
        rep["A"][T] = {"rho_pauc": rp, "rho_auc": ra, "delta": dl, "rho_loso_pauc_vs_target_auc": float(mix),
                       "target_auc_q": q.tolist(), "n_inverted": int(np.sum(np.array(ta) < 0.5))}
        L.append(f"| {T}{'' if T in DECIDE else ' (report only)'} | {rp[0]:.3f} | {ra[0]:.3f} [{ra[1]:.3f}, {ra[2]:.3f}] | "
                 f"{dl[0]:+.3f} [{dl[1]:+.3f}, {dl[2]:+.3f}] | {mix:.3f} | {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f} | "
                 f"{rep['A'][T]['n_inverted']}/200 |")
    nd = sum(1 for T in DECIDE if rep["A"][T]["delta"][1] > 0)
    nonneg = sum(1 for T in DECIDE if rep["A"][T]["rho_auc"][0] >= 0)
    if nd == 2 and nonneg >= 1:
        A = "A-STRONG: keep 'at operational false-alarm rates' in the framing"
    elif nd >= 1:
        A = "A-WEAK: operating point is an aggravating factor only; drop it from the title"
    else:
        A = "A-FAIL: drop the operating-point angle; reconsider whether to write the paper"
    rep["A"]["decision"] = A
    L += ["", f"**Gate A: {A}** (Delta CI lower > 0 in {nd}/2; rho_AUC >= 0 in {nonneg}/2)", ""]
    L += ["Default threshold 0.5 on target (report only): mean TPR / FPR / F1 of top-10 by LOSO vs all", ""]
    for T in nets:
        t = tabs[T]
        o = np.argsort([-x["loso"] for x in t])[:10]
        m = lambda k, idx: float(np.mean([t[i][k] for i in idx]))  # noqa: E731
        allx = range(len(t))
        L.append(f"- {T}: top-10 TPR {m('tpr05', o):.3f} FPR {m('fpr05', o):.4f} F1 {m('f105', o):.3f} | "
                 f"all TPR {m('tpr05', allx):.3f} FPR {m('fpr05', allx):.4f} F1 {m('f105', allx):.3f}")
    L.append("")

    # ---- load target scores
    sc_dir = d / "scores"
    meta, S = {}, {}
    for T in nets:
        mz = np.load(sc_dir / f"_meta_{T}.npz")
        meta[T] = {k: mz[k] for k in mz.files}
        S[T] = np.stack([np.load(sc_dir / f"{c['id']}_{T}.npy") for c in cfgs]).astype(np.float64)

    # ---- Gate N: block bootstrap of target measurement noise
    L += ["## Gate N: top-10-by-source minus all-config mean, target block bootstrap", "",
          "| target | d (point) | 95% CI | stored-score check max diff | oracle pAUC [95% CI] (TPR) |", "|---|---|---|---|---|"]
    rep["N"] = {}
    rng = np.random.default_rng(7)
    for T in nets:
        t = tabs[T]
        y = meta[T]["y"].astype(np.int8)
        blk = time_blocks(meta[T]["t"], NBLK)
        fps = [FastPauc(S[T][i], y, blk, NBLK) for i in range(len(cfgs))]
        one = np.ones((1, NBLK))
        chk = max(abs(fps[i](one)[0] - t[i]["target"]) for i in range(len(cfgs)))
        idx = rng.integers(0, NBLK, (a.boot, NBLK))
        W = np.stack([np.bincount(r, minlength=NBLK) for r in idx]).astype(float)
        M = np.empty((len(cfgs), a.boot))
        for j in range(0, a.boot, 100):
            for i in range(len(cfgs)):
                M[i, j:j + 100] = fps[i](W[j:j + 100])
        top = np.argsort([-x["loso"] for x in t])[:10]
        dd = M[top].mean(0) - M.mean(0)
        d0 = float(np.mean([t[i]["target"] for i in top]) - np.mean([x["target"] for x in t]))
        ci = np.quantile(dd, [0.025, 0.975])
        orc = int(np.argmax([x["target"] for x in t]))
        oci = np.quantile(M[orc], [0.025, 0.975])
        # rank of the best-on-target cluster: share of bootstrap draws in which the oracle stays >= 0.60
        rep["N"][T] = {"d": d0, "ci": ci.tolist(), "check": float(chk), "oracle": t[orc]["cfg"],
                       "oracle_ci": oci.tolist(), "rho_boot_q": None}
        L.append(f"| {T}{'' if T in DECIDE else ' (report only)'} | {d0:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {chk:.1e} | "
                 f"{t[orc]['cfg']} {t[orc]['target']:.4f} [{oci[0]:.4f}, {oci[1]:.4f}] ({tpr_of(t[orc]['target']) * 100:.1f}%) |")
        # also: bootstrap distribution of rho(LOSO, target)
        lo = np.array([x["loso"] for x in t])
        rb = [stats.spearmanr(lo, M[:, b]).correlation for b in range(a.boot)]
        rep["N"][T]["rho_boot_q"] = np.nanquantile(rb, [0.025, 0.5, 0.975]).tolist()
    nN = sum(1 for T in DECIDE if rep["N"][T]["ci"][1] < 0)
    rep["N"]["pass"] = nN == 2
    rep["N"]["n"] = nN
    L += ["", f"**Gate N: {'PASS' if nN == 2 else 'FAIL'}** (CI upper < 0 in {nN}/2 of {DECIDE})", "",
          "rho(LOSO, target) under target block bootstrap (2.5% / 50% / 97.5%): "
          + "; ".join(f"{T} {rep['N'][T]['rho_boot_q'][0]:.3f}/{rep['N'][T]['rho_boot_q'][1]:.3f}/{rep['N'][T]['rho_boot_q'][2]:.3f}"
                      for T in nets), ""]

    # ---- B: labels needed to select (exploratory)
    L += ["## B (exploratory): select with k labelled target attacks + 10k benign", "",
          "Mean target pAUC (TPR) of the selected config, evaluated on the remaining target rows.", "",
          "| target | source top-1 | random | oracle | " + " | ".join(f"k={k}" for k in (10, 30, 100, 300, 1000)) + " |",
          "|---|---|---|---|" + "---|" * 5]
    rep["B"] = {}
    rngb = np.random.default_rng(11)
    for T in DECIDE:
        t = tabs[T]
        y = meta[T]["y"].astype(np.int64)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        tg = np.array([x["target"] for x in t])
        src1 = tg[int(np.argmax([x["loso"] for x in t]))]
        row = {}
        for k in (10, 30, 100, 300, 1000):
            vals = []
            for _ in range(a.breps):
                p = rngb.choice(pos, min(k, len(pos)), replace=False)
                ng = rngb.choice(neg, min(10 * k, len(neg)), replace=False)
                sel = np.r_[p, ng]
                ysel = y[sel]
                best = int(np.argmax([fast_pauc(ysel, S[T][i][sel]) for i in range(len(cfgs))]))
                rest = np.ones(len(y), bool)
                rest[sel] = False
                vals.append(fast_pauc(y[rest], S[T][best][rest]))
            row[k] = (float(np.mean(vals)), float(np.quantile(vals, 0.1)), float(np.quantile(vals, 0.9)))
        rep["B"][T] = {"source_top1": float(src1), "random": float(tg.mean()), "oracle": float(tg.max()), "k": row}
        f = lambda v: f"{v:.4f} ({tpr_of(v) * 100:.1f}%)"  # noqa: E731
        L.append(f"| {T} | {f(src1)} | {f(tg.mean())} | {f(tg.max())} | " + " | ".join(f(row[k][0]) for k in row) + " |")
    L.append("")

    # ---- C: mechanism (exploratory)
    L += ["## C (exploratory): mechanism", "", "### C1 hyperparameters: Spearman with LOSO / with target (within family)", ""]
    hp = {"lgbm": ["num_leaves", "n_estimators", "learning_rate", "min_child_samples", "colsample_bytree"],
          "rf": ["max_depth", "min_samples_leaf"], "et": ["max_depth", "min_samples_leaf"], "mlp": ["width", "alpha"],
          "lr": ["C"]}

    def hv(c, h):
        p = c["params"]
        if h == "max_depth":
            return 64 if p["max_depth"] is None else p["max_depth"]
        if h == "width":
            return sum(p["hidden"])
        return p[h]
    for T in DECIDE:
        t = tabs[T]
        parts = []
        for fam, hs in hp.items():
            idx = [i for i, x in enumerate(t) if x["family"] == fam]
            for h in hs:
                v = [hv(t[i], h) for i in idx]
                if len(set(v)) < 2:
                    continue
                r1 = stats.spearmanr(v, [t[i]["loso"] for i in idx]).correlation
                r2 = stats.spearmanr(v, [t[i]["target"] for i in idx]).correlation
                parts.append(f"{fam}.{h} {r1:+.2f}/{r2:+.2f}")
        L.append(f"- {T}: " + "; ".join(parts))
    L += ["", "### C2 feature importance of tree models (3-source fit): top-10 by LOSO vs top-10 by target", ""]
    rep["C_importance"] = {}
    for T in DECIDE:
        t = tabs[T]
        tr = [i for i, x in enumerate(t) if x["family"] in ("lgbm", "rf", "et") and x["importance"]]
        bl = sorted(tr, key=lambda i: -t[i]["loso"])[:10]
        bt = sorted(tr, key=lambda i: -t[i]["target"])[:10]
        Is = np.mean([t[i]["importance"] for i in bl], 0)
        It = np.mean([t[i]["importance"] for i in bt], 0)
        diff = Is - It
        o = np.argsort(-np.abs(diff))[:8]
        rep["C_importance"][T] = {fnames[j]: [float(Is[j]), float(It[j])] for j in o}
        L.append(f"- {T} (share of importance, source-best / target-best): "
                 + "; ".join(f"{fnames[j]} {Is[j]:.2f}/{It[j]:.2f}" for j in o))
    L += ["", "### C3 target pAUC by attack family (benign + that family): top-10 by LOSO / all / top-10 by target", ""]
    d_ = cache_dir(cfg)
    for T in DECIDE:
        t = tabs[T]
        names = json.loads((d_ / f"{T}_test_a.json").read_text())
        y, av = meta[T]["y"], meta[T]["a"]
        bl = np.argsort([-x["loso"] for x in t])[:10]
        bt = np.argsort([-x["target"] for x in t])[:10]
        parts = []
        for code in np.unique(av[y == 1]):
            m = (y == 0) | (av == code)
            if (av[y == 1] == code).sum() < 50:
                continue
            pv = np.array([fast_pauc(y[m].astype(np.int64), S[T][i][m]) for i in range(len(cfgs))])
            parts.append(f"{names[int(code)]} (n={int((av[y == 1] == code).sum())}) "
                         f"{pv[bl].mean():.3f}/{pv.mean():.3f}/{pv[bt].mean():.3f}")
        L.append(f"- {T}: " + "; ".join(parts))
    L.append("")

    md = "\n".join(L) + "\n"
    (d / "report.md").write_text(md, encoding="utf-8")
    (d / "phase2_results.json").write_text(json.dumps(rep, indent=1, default=float))
    print(md)


if __name__ == "__main__":
    main()
