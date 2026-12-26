"""Post hoc: LOSO's best configurations against random ones for every way of averaging sources and seeds.

Fixed before the first run: four averages over sources (time blocks, whole network, and the mean of ranks and of z-scores, both of the
time-block scores: rank, z). Added last: ranks and z-scores of the whole-network scores (wrank, wz). Two ways to pool seeds (choose in each seed and average the detection; average the LOSO score over seeds and choose once), lists of 1, 5, 10, 20.
Random sets, also those with the same family mix, are shared by the three seeds. Two-sided p, Holm within the six older and the
three new networks for each column; every cell is reported.
    LONO_EXP=configs/confirm.yaml python -m tools.c2_pool   -> c2/phase9/pool.{md,json}
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from tools.c2_confirm_eval import detections, frozen
from tools.c2_n123 import CL, EQ, FAM, F, ONE, RUNS, ci, holm, load
from tools.c2_n5_report import FAMS, IDS, View
from tools.c2_phase2 import tpr_of

OUT, NEW, KS, BATCH, NB = Path("c2/phase9"), ("cupid", "rosids", "lspr6"), (1, 5, 10, 20), 50_000, 20
HOW, POOL = ("blocks", "rank", "z", "whole", "wrank", "wz"), ("each", "mean")


def averages(n):
    """Mean of ranks and mean of z-scores over sources (configurations x sources)."""
    return np.mean([rankdata(c) for c in n.T], 0), ((n - n.mean(0)) / np.where(n.std(0) > 0, n.std(0), 1)).mean(1)


def data():
    t, L, raw = {}, {}, {}
    for T in RUNS:
        fam = "nf" if T in FAMS["nf"][1] else "ext"
        x = [load(T, s) for s in range(3)]
        raw[T] = np.array([a["t"] for a in x])
        t[T] = 100 * tpr_of(raw[T])
        a, v = [averages(q["net"]) for q in x], [View(f"{fam}_s{s}", fam).loso(T) for s in range(3)]
        b = [averages(np.round(np.array(list(q[1].values())).T, 9)) for q in v]
        L[T] = {"blocks": [q["loso"] for q in x], "whole": [q[0] for q in v], "rank": [q[0] for q in a], "z": [q[1] for q in a], "wrank": [q[0] for q in b], "wz": [q[1] for q in b]}
    a, b = [], []
    for s in range(3):  # the three new networks share the four sources, hence one ranking
        v = View(f"ext_s{s}", "ext")
        n = np.array([[np.nanmean(np.array(v.R[(i, tuple(sorted(m for m in v.nets if m != n)))]["blocks"][n], float)) for n in v.nets] for i in IDS])
        a.append(averages(n))
        b.append(averages(np.round(np.array([v.score([m for m in v.nets if m != n], n, "dev") for n in v.nets]).T, 9)))
    for T in NEW:
        t[T] = detections(T)
        L[T] = {"blocks": [frozen("blocks", s) for s in range(3)], "whole": [frozen("whole", s) for s in range(3)], "rank": [q[0] for q in a], "z": [q[1] for q in a], "wrank": [q[0] for q in b], "wz": [q[1] for q in b]}
    return t, {T: {h: np.array(v) for h, v in d.items()} for T, d in L.items()}, raw


def run(t, L, sel, rng):
    """Observed values and p for the configurations in `sel`."""
    fam = FAM[sel]
    t, L = {T: v[:, sel] for T, v in t.items()}, {T: {h: v[:, sel] for h, v in d.items()} for T, d in L.items()}
    pos = {f: np.flatnonzero(fam == f) for f in F}
    obs, cnt = {}, {}
    for T in t:
        for h in HOW:
            each, one = [np.argsort(-L[T][h][s], kind="stable") for s in range(3)], np.argsort(-L[T][h].mean(0), kind="stable")
            for k in KS:
                for p, tops in (("each", [o[:k] for o in each]), ("mean", [one[:k]] * 3)):
                    obs[T, h, p, k] = (float(np.mean([t[T][s][tops[s]].mean() for s in range(3)])), [[int((fam[o] == f).sum()) for f in F] for o in tops])
                    cnt[T, h, p, k] = np.zeros(4)
    q95 = {T: [] for T in t}
    for _ in range(NB):
        R = rng.random((BATCH, len(sel))).argpartition(KS[-1], axis=1)[:, :KS[-1]]
        R = np.take_along_axis(R, rng.random(R.shape).argsort(1), 1)
        O = {f: pos[f][rng.random((BATCH, len(pos[f]))).argsort(1)] for f in F}
        for T in t:
            m = t[T].mean(0)
            cum = {f: [np.cumsum(np.hstack([np.zeros((BATCH, 1)), t[T][s][O[f][:, :KS[-1]]]]), 1) for s in range(3)] for f in F}
            null = {k: m[R[:, :k]].mean(1) for k in KS}
            q95[T].append(null[10])
            for h in HOW:
                for p in POOL:
                    for k in KS:
                        r, c = obs[T, h, p, k]
                        mix = sum(cum[f][s][:, c[s][j]] for s in range(3) for j, f in enumerate(F)) / (3 * k)
                        cnt[T, h, p, k] += [(null[k] <= r + 1e-9).mean(), (null[k] >= r - 1e-9).mean(), (mix <= r + 1e-9).mean(), (mix >= r - 1e-9).mean()]
    res = {T: {"mean": float(t[T].mean()), "null95": np.percentile(np.concatenate(q95[T]), [2.5, 97.5]).tolist(), "cells": {}} for T in t}
    for g in (tuple(RUNS), NEW):
        for h in HOW:
            for p in POOL:
                for k in KS:
                    P = {T: float(min(1, 2 * min(cnt[T, h, p, k][:2]) / NB)) for T in g}
                    Q = {T: float(min(1, 2 * min(cnt[T, h, p, k][2:]) / NB)) for T in g}
                    a, b = holm(P), holm(Q)
                    for T in g:
                        res[T]["cells"][f"{h}/{p}/{k}"] = {"det": obs[T, h, p, k][0], "p": P[T], "holm": a[T], "p_mix": Q[T], "holm_mix": b[T], "families": obs[T, h, p, k][1]}
    return res


def main():
    t, L, raw = data()
    np.savez_compressed(OUT / "pool_input.npz", **{f"t/{T}": v for T, v in t.items()}, **{f"L/{T}/{h}": v for T, d in L.items() for h, v in d.items()})
    with ProcessPoolExecutor(2) as ex:  # each has its own generator, so the order does not matter
        a = ex.submit(run, t, L, np.arange(200), np.random.default_rng(20261229))
        b = ex.submit(run, t, L, np.sort(np.unique(CL, return_index=True)[1]), np.random.default_rng(20261230))
        res = {"all": a.result(), "distinct": b.result()}
    lab = {}
    for T in RUNS:
        for h in (*HOW, "equal"):
            c = [ci(L[T]["blocks" if h == "equal" else h][s], raw[T][s], EQ if h == "equal" else ONE) for s in range(3)]
            lab.setdefault(T, {})[h] = "negative" if all(x[2] < 0 for x in c) else "positive" if all(x[1] > 0 for x in c) else "inconclusive" if all(x[1] <= 0 <= x[2] for x in c) else "not stable"
    res["labels"] = lab
    res["spread"] = {T: [float(np.percentile(v, 90) - np.percentile(v, 10)) for v in raw[T]] for T in RUNS}
    u = np.sort(np.unique(CL, return_index=True)[1])
    res["rho_distinct"] = {T: {h: [[float(spearmanr(L[T][h][s], t[T][s])[0]), float(spearmanr(L[T][h][s][u], t[T][s][u])[0])] for s in range(3)] for h in ("blocks", "whole")} for T in t}
    res["gap"] = {}
    for T in t:
        x = lambda k: float(np.mean([t[T][b][np.argsort(-t[T][a], kind="stable")[:k]].mean() for a in range(3) for b in range(3) if a != b]))  # noqa: B023, E731
        res["gap"][T] = {"best1": x(1), "best10": x(10), "best_same": float(t[T].max(1).mean())}
    (OUT / "pool.json").write_text(json.dumps(res, indent=1))
    md = ["# LOSO's best configurations by source average and seed pooling (post hoc)", "", "Detection % (Holm p; Holm p, same family mix). each: chosen in each seed; mean: chosen once by the seed-mean LOSO score.", ""]
    for w in ("all", "distinct"):
        for k in KS:
            md += [f"## {w}, {k} configurations", "", "| target | mean [95% of random tens] | " + " | ".join(f"{h}, {p}" for h in HOW for p in POOL) + " |", "|" + "---|" * (2 + len(HOW) * len(POOL))]
            for T, r in res[w].items():
                md.append(f"| {T} | {r['mean']:.1f} [{r['null95'][0]:.1f}, {r['null95'][1]:.1f}] | " + " | ".join(f"{c['det']:.1f} ({c['holm']:.4f}; {c['holm_mix']:.4f})" for c in (r["cells"][f"{h}/{p}/{k}"] for h in HOW for p in POOL)) + " |")
            md.append("")
    md += ["Sign labels: " + json.dumps(lab), "", "Spread of target pAUC (P90-P10): " + json.dumps({T: np.round(v, 4).tolist() for T, v in res["spread"].items()}), "", "Gap: " + json.dumps({T: {k: round(x, 1) for k, x in v.items()} for T, v in res["gap"].items()})]
    (OUT / "pool.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
