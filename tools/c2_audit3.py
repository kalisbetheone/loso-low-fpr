"""R2 of the analysis plan: training on the labelled flows, against choosing a model with them.

    python -m tools.c2_audit3 [--workers 5] [--time]     -> c2/phase8/audit3.jsonl (resumes), then the verdict
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
import tools.c2_e_run as E  # noqa: E402
from pathlib import Path  # noqa: E402
from lono.features import feature_names  # noqa: E402
from tools.c2_audit2 import load, low_priority  # noqa: E402
from tools.c2_b1_labels import _models  # noqa: E402
from tools.c2_n5_report import FAMS, P8  # noqa: E402
from tools.c2_phase2 import fast_pauc, tpr_of  # noqa: E402
from tools.c2_rerun import _test_rows_seeded  # noqa: E402
from lono.common import load_exp  # noqa: E402

OUT, W = P8 / "audit3.jsonl", {}
MS, DRAWS, TARGETS = (100, 500), 8, [(f, T) for f in FAMS for T in FAMS[f][1]]


def data(fam, T, s):
    if W.get("key") == (fam, T, s):
        return W
    cfg = load_exp(FAMS[fam][3])
    E.MASKS = Path("c2/phase5/masks" if fam == "nf" else "c2/phase6/masks")
    ncol = len(feature_names(cfg.get("include_ttl", False)))
    if W.get("T") != (fam, T):
        Xs, ys = [], []
        for n in cfg["networks"]:
            if n != T:
                X, y, t = C._load(cfg, n, "dev_fit", ncol)
                r = E.protocol_rows(n, "dev_fit", y, t, "P2")
                Xs.append(X[r])
                ys.append(y[r])
        W["src"] = np.vstack(Xs), np.concatenate(ys)
        X, y, t = C._load(cfg, T, "dev_eval", ncol)
        r = E.protocol_rows(T, "dev_eval", y, t, "P2")
        b, p = np.flatnonzero(y[r] == 0), np.flatnonzero(y[r] == 1)
        k = min(len(p), int(round(len(b) * 0.01 / 0.99)))
        i = r[np.sort(np.r_[b, np.random.default_rng(C.SEED + 7).choice(p, k, replace=False)])]  # as in c2_n_run
        W["pool"], W["T"] = (X[i], y[i]), (fam, T)
    base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, T)
    X, y, t = C._load(cfg, T, "test", ncol, base)
    r = E.protocol_rows(T, "test", y, t, "P2", base)
    b = r[y[r] == 0]
    r = np.sort(np.r_[r[y[r] == 1], np.random.default_rng(3).choice(b, min(60000, len(b)), replace=False)])
    W["test"] = X[r], y[r].astype(np.int64)
    H, yl, *_ = load(fam, T, s, np.random.default_rng([7, s]))
    assert np.array_equal(yl, W["pool"][1])
    h = H.mean(0)
    W["w"], W["key"] = {"disagree": h * (1 - h), "random": np.ones(len(h))}, (fam, T, s)
    return W


def job(a):
    from lightgbm import LGBMClassifier
    from sklearn.preprocessing import StandardScaler
    fam, T, s, rep = a
    d, lg = data(fam, T, s), lambda Z: np.log1p(np.maximum(Z, 0))
    (X, y), (Xe, ye), (Xs, ys) = d["pool"], d["test"], d["src"]
    out, sec = [], {}
    for how, w in d["w"].items():
        for m in MS:
            rng = np.random.default_rng([20261223, TARGETS.index((fam, T)), s, rep, m, how == "random"])
            i = np.unique(rng.choice(len(y), m, p=w / w.sum()))
            Xl, yl, r = X[i], y[i], {}
            flat = 100 * tpr_of(fast_pauc(ye, np.zeros(len(ye))))
            for name, mk in _models().items():
                t0 = time.time()
                if len(np.unique(yl)) < 2:
                    r[name] = flat
                    continue
                if name == "lr":
                    sc = StandardScaler().fit(lg(Xl))
                    p = mk().fit(sc.transform(lg(Xl)), yl).predict_proba(sc.transform(lg(Xe)))[:, 1]
                else:
                    p = mk().fit(Xl, yl).predict_proba(Xe)[:, 1]
                r[name] = 100 * tpr_of(fast_pauc(ye, p.astype(np.float64)))
                sec[name] = sec.get(name, 0) + time.time() - t0
            t0 = time.time()
            g = LGBMClassifier(num_leaves=15, n_estimators=200, min_child_samples=5, verbose=-1, n_jobs=1, random_state=0)
            g.fit(np.vstack([Xs, Xl]), np.r_[ys, yl], sample_weight=np.r_[np.ones(len(ys)), np.full(len(yl), 10.0)])
            r["pooled"] = 100 * tpr_of(fast_pauc(ye, g.predict_proba(Xe)[:, 1].astype(np.float64)))
            sec["pooled"] = sec.get("pooled", 0) + time.time() - t0
            out.append({"T": T, "s": s, "rep": rep, "how": how, "m": m, "attacks": int(yl.sum()), "flows": len(i), "det": r})
    return out, sec


def report():
    from collections import defaultdict
    Q = defaultdict(list)
    for r in map(json.loads, OUT.read_text().splitlines()):
        for k, v in r["det"].items():
            Q[(r["T"], r["m"], k, r["how"])].append(v)
        Q[(r["T"], r["m"], "attacks", r["how"])].append(r["attacks"])
    n = {len(v) for v in Q.values()}
    if n != {3 * DRAWS}:
        raise SystemExit(f"incomplete: draws per cell {n}")
    A = json.loads((P8 / "audit2.json").read_text())["R"]
    sel = {(T, m): np.mean([A[T][s]["ours"][str(m)] for s in A[T]]) for _, T in TARGETS for m in MS}
    names = [(k, h) for h in ("disagree", "random") for k in ("lgbm", "rf", "et", "lr", "pooled")]
    print("Detection (%), mean of 3 seeds x 8 draws. d = labels by disagreement, r = random labels.\n")
    print("| target | m | choose a model | " + " | ".join(f"{k} {h[0]}" for k, h in names) + " | attacks d / r |\n|" + "---|" * (len(names) + 4))
    for _, T in TARGETS:
        for m in MS:
            print(f"| {T} | {m} | **{sel[T, m]:.1f}** | " + " | ".join(f"{np.mean(Q[(T, m) + c]):.1f}" for c in names) + f" | {np.mean(Q[T, m, 'attacks', 'disagree']):.0f} / {np.mean(Q[T, m, 'attacks', 'random']):.0f} |")
    res = {}
    for m in MS:
        wins = {f"{k} {h}": sum(np.mean(Q[T, m, k, h]) > sel[T, m] for _, T in TARGETS) for k, h in names}
        lose = {f"{k} {h}": sum(np.mean(Q[T, m, k, h]) < sel[T, m] for _, T in TARGETS) for k, h in names}
        v = "STOP" if max(wins.values()) >= 4 else "GO ON" if min(lose.values()) >= 4 else "MIXED"
        res[m] = {"training_better_on": wins, "result": v}
        print(f"\nm={m}: targets (of 6) where training is better: {wins} -> {v}" + ("" if m == 100 else " (not the rule, m = 100 is)"))
    (P8 / "audit3.json").write_text(json.dumps({"result": res[100]["result"], "by_m": res, "cells": {"/".join(map(str, k)): float(np.mean(v)) for k, v in Q.items()}}, indent=1, default=int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    if a.time:
        for c in (("ext", "usb", 0, 0), ("nf", "unsw", 0, 0)):
            t0 = time.time()
            d = data(*c[:3])
            print(c, "load", round(time.time() - t0, 1), "src", d["src"][0].shape, "pool", d["pool"][0].shape, "test", d["test"][0].shape, flush=True)
            print("  seconds for 4 fits each:", {k: round(v, 1) for k, v in job(c)[1].items()}, flush=True)
        return
    done = {(r["T"], r["s"], r["rep"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    jobs = [(f, T, s, k) for f, T in TARGETS for s in range(3) for k in range(DRAWS) if (T, s, k) not in done]
    with ProcessPoolExecutor(a.workers, initializer=low_priority) as ex, open(OUT, "a", encoding="utf-8") as fh:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            fh.write("".join(json.dumps(r, default=float) + "\n" for r in f.result()[0]))
            fh.flush()
            os.fsync(fh.fileno())
    report()


if __name__ == "__main__":
    main()
