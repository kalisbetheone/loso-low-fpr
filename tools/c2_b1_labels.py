"""C2 phase 3, A4 + B1 (analysis plan): what to do with k labelled target attacks + 10k benign.

Two label regimes on the target test subsample:
  temporal : labels drawn from the earliest 20% (by flow time), evaluation on the later 80%
  random   : labels drawn from all rows, evaluation on the remaining rows (as in phase 2)
For each draw we compare
  select  : pick, among the 200 source-trained configurations (phase-2 stored scores), the one with the
            best pAUC@1% on the labelled rows (ties broken at random)
  train   : train a detector on the labelled rows only (LightGBM / RF / ET / logistic regression)
  pooled  : LightGBM on the three sources' dev_fit plus the labelled target rows (target weight x10)
  source  : the configuration ranked first by source LOSO;  random : mean over all 200 configurations

    python -m tools.c2_b1_labels [--workers 6] [--out c2/phase3]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from lono.common import cache_dir, load_exp
from lono.features import feature_names
from tools.c2_check import configs
from tools.c2_phase2 import fast_pauc, load_rows, table, tpr_of

TARGETS = ["unsw", "ton"]
KS = [10, 30, 100, 300, 1000]
REPS_SELECT = 200
REPS_TRAIN = 50
SEED = 20261221
W = {}


def draws(meta, regime, k, reps, seed):
    y, t = meta["y"], meta["t"]
    n = len(y)
    if regime == "temporal":
        cut = np.quantile(t, 0.2)
        pool = np.flatnonzero(t <= cut)
        evalm = t > cut
    else:
        pool = np.arange(n)
        evalm = None
    pa, pb = pool[y[pool] == 1], pool[y[pool] == 0]
    if len(pa) < k or len(pb) < 10 * k:
        return None
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        sel = np.r_[rng.choice(pa, k, replace=False), rng.choice(pb, 10 * k, replace=False)]
        if evalm is None:
            ev = np.ones(n, bool)
            ev[sel] = False
        else:
            ev = evalm
        out.append((sel, ev))
    return out


def init_worker(targets):
    cfg = load_exp()
    ncol = len(feature_names(cfg.get("include_ttl", False)))
    d = cache_dir(cfg)
    nets = list(cfg["networks"])
    for T in targets:
        m = np.load(f"c2/phase2/scores/_meta_{T}.npz")
        X = np.load(d / f"{T}_test_X.npy", mmap_mode="r")
        W[("X", T)] = np.nan_to_num(np.asarray(X[m["rows"], :ncol], dtype=np.float32))
        W[("meta", T)] = {k: m[k] for k in m.files}
        src = [n for n in nets if n != T]
        Xs = [np.nan_to_num(np.asarray(np.load(d / f"{n}_dev_fit_X.npy", mmap_mode="r")[:, :ncol], dtype=np.float32))
              for n in src]
        ys = [np.load(d / f"{n}_dev_fit_y.npy").astype(np.int8) for n in src]
        W[("src", T)] = (np.vstack(Xs), np.concatenate(ys))


def _models():
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    return {
        "lgbm": lambda: LGBMClassifier(num_leaves=15, n_estimators=200, min_child_samples=5, verbose=-1, n_jobs=1,
                                       random_state=0),
        "rf": lambda: RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0),
        "et": lambda: ExtraTreesClassifier(n_estimators=200, n_jobs=1, random_state=0),
        "lr": lambda: LogisticRegression(max_iter=500),
    }


def train_job(T, regime, k, rep, sel, ev):
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    X, y = W[("X", T)], W[("meta", T)]["y"].astype(np.int64)
    Xl, yl = X[sel], y[sel]
    Xe, ye = X[ev], y[ev]
    res = {}
    for name, mk in _models().items():
        m = mk()
        if name == "lr":
            sc = StandardScaler().fit(np.log1p(np.maximum(Xl, 0)))
            m.fit(sc.transform(np.log1p(np.maximum(Xl, 0))), yl)
            s = m.predict_proba(sc.transform(np.log1p(np.maximum(Xe, 0))))[:, 1]
        else:
            m.fit(Xl, yl)
            s = m.predict_proba(Xe)[:, 1]
        res[name] = fast_pauc(ye, s.astype(np.float64))
    from lightgbm import LGBMClassifier
    Xs, ys = W[("src", T)]
    m = LGBMClassifier(num_leaves=15, n_estimators=200, min_child_samples=5, verbose=-1, n_jobs=1, random_state=0)
    m.fit(np.vstack([Xs, Xl]), np.r_[ys, yl], sample_weight=np.r_[np.ones(len(ys)), np.full(len(yl), 10.0)])
    res["pooled"] = fast_pauc(ye, m.predict_proba(Xe)[:, 1].astype(np.float64))
    return {"T": T, "regime": regime, "k": k, "rep": rep, "train": res, "seconds": time.time() - t0}


def _run(args):
    try:
        return train_job(*args)
    except Exception as e:  # keep going, report
        return {"T": args[0], "regime": args[1], "k": args[2], "rep": args[3], "error": repr(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="c2/phase3")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_exp()
    nets = list(cfg["networks"])
    cfgs = configs()
    R = load_rows("c2/phase2/raw.jsonl")
    sel_rows, jobs = [], []
    rng_tie = np.random.default_rng(SEED + 99)
    for T in TARGETS:
        tab = table(R, cfgs, nets, T)
        top1 = int(np.argmax([x["loso"] for x in tab]))
        m = np.load(f"c2/phase2/scores/_meta_{T}.npz")
        meta = {k: m[k] for k in m.files}
        y = meta["y"].astype(np.int64)
        S = np.stack([np.load(f"c2/phase2/scores/{c['id']}_{T}.npy") for c in cfgs]).astype(np.float64)
        for regime in ["temporal", "random"]:
            for k in KS:
                dr = draws(meta, regime, k, REPS_SELECT, SEED + 1000 * KS.index(k) + (0 if regime == "temporal" else 7))
                if dr is None:
                    print(f"[b1] skip {T} {regime} k={k}: not enough labelled rows in the pool", flush=True)
                    continue
                ev0 = dr[0][1]
                for rep, (sel, ev) in enumerate(dr):
                    scs = np.array([fast_pauc(y[sel], S[i][sel]) for i in range(len(cfgs))])
                    best = np.flatnonzero(scs == scs.max())
                    pick = int(rng_tie.choice(best))
                    rec = {"T": T, "regime": regime, "k": k, "rep": rep, "n_tied": int(len(best)),
                           "select": fast_pauc(y[ev], S[pick][ev]), "picked": cfgs[pick]["id"]}
                    if rep == 0 or regime == "random":
                        rec["source"] = fast_pauc(y[ev], S[top1][ev])
                        rec["random"] = float(np.mean([fast_pauc(y[ev], S[i][ev]) for i in range(len(cfgs))])) \
                            if rep == 0 else None
                    sel_rows.append(rec)
                    if rep < REPS_TRAIN:
                        jobs.append((T, regime, k, rep, sel, ev))
                print(f"[b1] {T} {regime} k={k}: selection done ({len(dr)} draws)", flush=True)
                if regime == "temporal":
                    # fixed evaluation set: store source/random/oracle once
                    orc = max(fast_pauc(y[ev0], S[i][ev0]) for i in range(len(cfgs)))
                    sel_rows.append({"T": T, "regime": regime, "k": k, "oracle_eval": orc})
        del S
    (out / "b1_select.jsonl").write_text("\n".join(json.dumps(r, default=float) for r in sel_rows) + "\n")
    print(f"[b1] {len(jobs)} training jobs, {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, initargs=(TARGETS,)) as ex, \
            open(out / "b1_train.jsonl", "w", encoding="utf-8") as fh:
        futs = [ex.submit(_run, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            if "error" in r:
                print(f"[b1] ERROR {r}", flush=True)
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"[b1 {el / 60:5.1f} min] {i}/{len(jobs)} | ETA {el / i * (len(jobs) - i) / 60:.0f} min", flush=True)
    print("[b1] done", flush=True)


if __name__ == "__main__":
    main()
