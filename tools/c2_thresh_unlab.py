"""thresholds from unlabelled target traffic for the ten best by LOSO, from stored scores (no training).

    LONO_EXP=configs/confirm.yaml python -m tools.c2_thresh_unlab <dir with scores/>   -> c2/phase10/thresh_unlab.{json,md}   (needs the datasets for the start times)
The target's test flows are split in half within each class, by start time or at random. A sample of the first half with a given share of attacks sets
the threshold: the smallest sample score with at most a share alpha of the sample above it. FPR and TPR are measured on the second half.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tools.c2_check as C
import tools.c2_e_run as E
from lono.common import load_exp
from lono.features import feature_names
from tools.c2_audit2 import low_priority
from tools.c2_n123 import CF
from tools.c2_rerun import _test_rows_seeded
from tools.c2_thresh_run import ALPHA, EXT, NEW, NF, OLD, P10, part, rates, threshold

SHARES, DRAWS, SIZE = (0.01, 0.0, 0.05), 20, 20000
T9 = (*OLD, *NEW)


def times(net, s):
    """Start times in the order of part(net, "test", s)."""
    conf, ph = ("experiment", 5) if net in NF else ("external", 6) if net in EXT else ("confirm", 9)
    cfg = load_exp(f"configs/{conf}.yaml")
    n, E.MASKS = len(feature_names(cfg.get("include_ttl", False))), Path(f"c2/phase{ph}/masks")
    base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net)
    _, y, t = C._load(cfg, net, "test", n, base)
    r = E.protocol_rows(net, "test", y, t, "P2", base)
    return np.asarray(t)[r].astype(np.int64), y[r].astype(int)


def one(a):
    T, s, src = a
    _, y, _, n = part(T, "test", s)
    t, y2 = times(T, s)
    assert (y == y2).all()
    with np.load("c2/phase9/pool_input.npz") as z:
        ten = [CF[i]["id"] for i in np.argsort(-z[f"L/{T}/whole"][s], kind="stable")[:10]]
    files = {f.name: f for f in Path(src).rglob("scores/*.npz")}
    S = [np.load(files[f"{s}_{'new' if T in NEW else T}_{c}.npz"])[T].astype(float) for c in ten]
    out = {"target": [[rates(threshold([z[y == 0]], al), z, y, n) for al in ALPHA] for z in S], "sizes": {}}
    for how in ("time", "random"):
        if how == "time" and T == "hikari":
            continue
        rng, R = np.random.default_rng([20261224, T9.index(T), s, how == "time"]), {p: np.zeros((10, 2, DRAWS, 4)) for p in SHARES}
        for d in range(DRAWS):
            first = np.zeros(len(y), bool)
            for c in (0, 1):
                i = np.flatnonzero(y == c)
                first[i] = t[i] <= np.median(t[i]) if how == "time" else rng.permutation(len(i)) < len(i) // 2
            B, A, late = np.flatnonzero(first & (y == 0)), np.flatnonzero(first & (y == 1)), ~first
            for p in SHARES:
                nb = min(len(B), round(SIZE * (1 - p)))
                na = round(nb * p / (1 - p))
                assert na <= len(A), (T, p)
                k = np.r_[rng.choice(B, nb, replace=False), rng.choice(A, na, replace=False)]
                out["sizes"][f"{how}/{p}"] = [nb, na, int((late & (y == 0)).sum()), int((late & (y == 1)).sum())]
                for j, z in enumerate(S):
                    R[p][j, :, d] = [rates(threshold([z[k]], al), z[late], y[late], n[late]) for al in ALPHA]
        for p in SHARES:
            out[f"{how}/{p}"] = R[p].mean(2).tolist()  # configuration, alpha, [fpr, tpr, fpr and tpr on flows as distributed]
        out[f"oracle_late/{how}"] = [[rates(threshold([z[late & (y == 0)]], al), z[late], y[late], n[late])[1] for al in ALPHA] for z in S] if how == "time" else None
    return T, s, out


def verdict(m, a):
    return "holds" if (m <= 2 * a).all() else "exceeded" if (m > 2 * a).all() else "not stable"


def main(src):
    with ProcessPoolExecutor(5, initializer=low_priority) as ex:
        raw = {(T, s): o for T, s, o in ex.map(one, [(T, s, src) for T in T9 for s in range(3)])}
    res = {}
    for T in T9:
        r = res[T] = {"sizes": raw[T, 0]["sizes"], "cells": {}}
        for how in ("time", "random"):
            for p in SHARES:
                if f"{how}/{p}" not in raw[T, 0]:
                    continue
                q = np.array([raw[T, s][f"{how}/{p}"] for s in range(3)])  # seed, configuration, alpha, rate
                for m, a in enumerate(ALPHA):
                    f, g = np.median(q[:, :, m, 0], 1), np.median(q[:, :, m, 2], 1)
                    r["cells"][f"{how}/{p}/{a}"] = {"median_fpr": f.tolist(), "mean": q[:, :, m].mean((0, 1)).tolist(), "fpr_range": [float(q[:, :, m, 0].min()), float(q[:, :, m, 0].max())], "verdict": verdict(f, a),
                                                    "median_fpr_distributed": g.tolist(), "verdict_distributed": verdict(g, a), "usable": float(((q[:, :, m, 0] <= 2 * a) & (q[:, :, m, 1] >= .1)).mean())}
        r["target_tpr"] = np.array([raw[T, s]["target"] for s in range(3)])[:, :, :, 1].mean((0, 1)).tolist()
        r["target_tpr_late"] = np.array([raw[T, s]["oracle_late/time"] for s in range(3)]).mean((0, 1)).tolist() if T != "hikari" else None
    (P10 / "thresh_unlab.json").write_text(json.dumps(res, indent=1))
    pc, md = lambda v: f"{100 * v:.2f}", ["# Thresholds from unlabelled target traffic, ten best by LOSO (post hoc)"]
    for how in ("time", "random"):
        for p in SHARES:
            md += ["", f"## split: {how}, attacks in the sample: {100 * p:g}%", "", "| target | " + " | ".join(f"{100 * a:g}%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late)" for a in ALPHA) + " |", "|" + "---|" * 11]
            for T, r in res.items():
                h = how if T != "hikari" else "random"
                L = []
                for m, a in enumerate(ALPHA):
                    c = r["cells"][f"{h}/{p}/{a}"]
                    L += [" / ".join(map(pc, c["median_fpr"])), f"{pc(c['mean'][0])} / {pc(c['mean'][1])}", f"{c['verdict']} ({c['verdict_distributed']})", pc(c["usable"]), f"{pc(r['target_tpr'][m])} / {pc(r['target_tpr_late'][m]) if r['target_tpr_late'] else '-'}"]
                md.append(f"| {T} | " + " | ".join(L) + " |")
    (P10 / "thresh_unlab.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print({T: r["sizes"].get("time/0.01", r["sizes"]["random/0.01"]) for T, r in res.items()})


if __name__ == "__main__":
    main(sys.argv[1])
