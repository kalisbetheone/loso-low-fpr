"""Stage 5 runs for E2 and E4 (the analysis plan): retrain under a data protocol, for the two decision targets.

    python -m tools.c2_e_run --masks
    python -m tools.c2_e_run --out c2/phase5/p2_s0 --proto P2 [--seed-offset 1] [--grid population|capacity]

Protocols (exact float32 match on the 45 features):
    orig  data as in the earlier stages
    P2    one row per (vector, label) in each subset
    P2c   P2, and vectors carrying both labels anywhere in the network are dropped
    P3    P2 on time-cut subsets: dev_fit first 60%, dev_eval last 40%, target last 80%
Resumes from <out>/raw.jsonl.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
from lono.common import cache_dir, load_exp, time_blocks  # noqa: E402
from lono.features import feature_names  # noqa: E402
from tools.c2_phase2 import fast_pauc  # noqa: E402
from tools.c2_rerun import _test_rows_seeded  # noqa: E402

TARGETS = load_exp().get("targets", ["unsw", "ton"])  # LONO_EXP=configs/external.yaml selects the E6 networks
MASKS = Path(load_exp().get("mask_dir", "c2/phase5/masks"))
OPT = {}


def row_ids(X):
    X = np.ascontiguousarray(X) + np.float32(0)  # -0.0 -> 0.0
    v = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    return np.unique(v, return_inverse=True)[1].ravel()


def make_mask(net):
    """Vector ids shared by the three subsets of one network, and whether each vector carries both labels."""
    cfg = load_exp()
    ncol = len(feature_names(cfg.get("include_ttl", False)))
    parts = [C._load(cfg, net, s, ncol)[:2] for s in ("dev_fit", "dev_eval", "test")]
    ids = row_ids(np.vstack([p[0] for p in parts]))
    y = np.concatenate([p[1] for p in parts])
    n = ids.max() + 1
    both = (np.bincount(ids[y == 0], minlength=n) > 0) & (np.bincount(ids[y == 1], minlength=n) > 0)
    k = np.cumsum([0] + [len(p[1]) for p in parts])
    MASKS.mkdir(parents=True, exist_ok=True)
    np.savez(MASKS / f"{net}.npz", **{s: ids[k[i]:k[i + 1]] for i, s in enumerate(("dev_fit", "dev_eval", "test"))},
             both=both)
    return net, int(n), int(both.sum())


def protocol_rows(net, split, y, t, proto, base=None):
    """Positions (into the rows given by `base`, default the whole subset) kept under a protocol."""
    n = len(y)
    if proto == "orig":
        return np.arange(n)
    m = np.load(MASKS / f"{net}.npz")
    ids = m[split] if base is None else m[split][base]
    keep = np.ones(n, bool)
    if proto == "P3":
        keep &= {"dev_fit": t <= np.quantile(t, 0.6), "dev_eval": t > np.quantile(t, 0.6),
                 "test": t > np.quantile(t, 0.2)}[split]
    if proto == "P2c":
        keep &= ~m["both"][ids]
    pos = np.flatnonzero(keep)
    _, first = np.unique(ids[pos].astype(np.int64) * 2 + y[pos], return_index=True)
    return np.sort(pos[first])


def grid(name):
    if name == "population":
        return C.configs()
    out = []
    for f in ("rf", "et"):
        for j, d in enumerate([2, 4, 8, 16, 32, None]):
            out.append({"id": f"{f}_cap{j}", "family": f, "seed": 0,
                        "params": {"max_depth": d, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 60}})
    for j, l in enumerate([7, 15, 31, 63, 127, 255]):
        out.append({"id": f"lgbm_cap{j}", "family": "lgbm", "seed": 0,
                    "params": {"num_leaves": l, "learning_rate": 0.1, "n_estimators": 200, "min_child_samples": 20}})
    return out


def init(opt):
    OPT.update(opt)
    cfg = load_exp()
    ncol = len(feature_names(cfg.get("include_ttl", False)))
    s = opt["seed_offset"]
    rowsf = _test_rows_seeded(s) if s and not opt["fixed_target"] else C.test_rows
    D = C.D
    D["nets"] = list(cfg["networks"])
    for n in D["nets"]:
        for split in ("dev_fit", "dev_eval"):
            X, y, t = C._load(cfg, n, split, ncol)
            r = protocol_rows(n, split, y, t, opt["proto"])
            D[(split, n)] = (X[r], y[r], time_blocks(t[r], 3))
        if n in TARGETS:
            b = rowsf(cfg, n)
            X, y, t = C._load(cfg, n, "test", ncol, b)
            r = protocol_rows(n, "test", y, t, opt["proto"], b)
            D[("test", n)] = (X[r], y[r])


def tpr_at(y, s, a):
    """TPR at the lowest observed threshold whose FPR is at most a."""
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    e = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    fp, tp = np.cumsum(y == 0)[e] / max(1, (y == 0).sum()), np.cumsum(y == 1)[e] / max(1, (y == 1).sum())
    k = int(np.searchsorted(fp, a, side="right"))
    return float(tp[k - 1]) if k else 0.0


def job(c, train):
    t0 = time.time()
    D = C.D
    c = dict(c)
    if c["family"] != "lr":
        c["seed"] += 1000 * OPT["seed_offset"]
    model, needs_scale = C.build(c)
    X = np.vstack([D[("dev_fit", n)][0] for n in train])
    y = np.concatenate([D[("dev_fit", n)][1] for n in train])
    scaler = None
    if needs_scale:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, scaler)
    model.fit(X, y)

    def score(Xe):
        return model.predict_proba(C._prep(Xe, scaler) if scaler is not None else Xe)[:, 1]

    res = {}
    if OPT["grid"] == "capacity":
        res["train"] = C.pauc(y, model.predict_proba(X)[:, 1])
    others = [n for n in D["nets"] if n not in train]
    if len(train) == 2:
        for v in others:
            if not any(T not in train and T != v for T in TARGETS):
                continue  # this unit serves no decision target
            Xe, ye, b = D[("dev_eval", v)]
            s = score(Xe)
            res[f"loso:{v}"] = [C.pauc(ye[b == k], s[b == k]) for k in range(3)]
            res[f"loso_auc:{v}"] = [C.auc(ye[b == k], s[b == k]) for k in range(3)]
    else:
        T = others[0]
        si = [score(D[("dev_eval", n)][0]) for n in train]
        ys = np.concatenate([D[("dev_eval", n)][1] for n in train])
        res["iid"], res["iid_auc"] = C.pauc(ys, np.concatenate(si)), C.auc(ys, np.concatenate(si))
        Xt, yt = D[("test", T)]
        st = score(Xt)
        res[f"target:{T}"], res[f"target_auc:{T}"] = C.pauc(yt, st), C.auc(yt, st)
        res[f"tpr001:{T}"], res[f"tpr01:{T}"] = tpr_at(yt, st, 0.001), tpr_at(yt, st, 0.01)
    return {"cfg": c["id"], "train": list(train), "res": res, "seconds": time.time() - t0}


def _run(c, train):
    try:
        return job(c, train)
    except Exception as e:
        return {"cfg": c["id"], "train": list(train), "error": repr(e)[:300]}


def trainsets(nets):
    out = set()
    for T in TARGETS:
        S = [n for n in nets if n != T]
        out |= {tuple(sorted(p)) for p in itertools.combinations(S, 2)} | {tuple(sorted(S))}
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--proto", default="orig", choices=["orig", "P2", "P2c", "P3"])
    ap.add_argument("--grid", default="population", choices=["population", "capacity"])
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--fixed-target", action="store_true", help="keep the seed-0 target subsample")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--every", type=int, default=1, help="use every n-th configuration (check runs)")
    ap.add_argument("--families", help="comma-separated; default all")
    a = ap.parse_args()
    nets = list(load_exp()["networks"])
    if a.masks:
        with ProcessPoolExecutor(max_workers=2) as ex:
            for r in ex.map(make_mask, nets):
                print("[masks] net=%s vectors=%d with both labels=%d" % r, flush=True)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    opt = {"proto": a.proto, "grid": a.grid, "seed_offset": a.seed_offset, "fixed_target": a.fixed_target}
    (out / "options.json").write_text(json.dumps(opt, indent=1))
    raw = out / "raw.jsonl"
    done = set()
    if raw.exists():
        for ln in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if "error" not in r:
                done.add((r["cfg"], tuple(sorted(r["train"]))))
    jobs = [(c, t) for c in grid(a.grid)[::a.every] if not a.families or c["family"] in a.families.split(",") for t in trainsets(nets) if (c["id"], t) not in done]
    jobs = [jobs[i] for i in np.random.default_rng(1).permutation(len(jobs))]
    print(f"[e_run {a.out}] {len(jobs)} jobs ({len(done)} done), {a.workers} workers, {opt}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init, initargs=(opt,)) as ex, \
            open(raw, "a", encoding="utf-8") as fh:
        futs = [ex.submit(_run, c, t) for c, t in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            if "error" in r:
                print(f"[e_run] ERROR {r}", flush=True)
            if k % 200 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"[e_run {a.out} {el / 60:5.1f} min] {k}/{len(jobs)} | ETA {el / k * (len(jobs) - k) / 60:.0f} min",
                      flush=True)
    print(f"[e_run {a.out}] done", flush=True)


if __name__ == "__main__":
    main()
