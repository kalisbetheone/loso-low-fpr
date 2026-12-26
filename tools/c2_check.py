"""C2 check: does source validation anti-predict target performance at FPR <= 1% for standard models?

Pre-specified in the analysis plan. CPU only.

    python -m tools.c2_check [--out c2] [--workers 12] [--limit N] [--analyze-only]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

import os

from lono.common import cache_dir, load_exp, time_blocks
from lono.features import feature_names

SEED = 20261219
MAX_FPR = 0.01
TEST_CAP = {"benign": 250_000, "attack": 60_000}
FAMILIES = {"lgbm": 80, "rf": 40, "et": 20, "lr": 20, "mlp": 40}

D = {}  # per-worker data


def configs():
    rng = np.random.default_rng(SEED)
    pick = lambda xs: xs[int(rng.integers(len(xs)))]  # noqa: E731
    out = []
    for fam, n in FAMILIES.items():
        for i in range(n):
            if fam == "lgbm":
                p = {"num_leaves": pick([7, 15, 31, 63, 127, 255]), "learning_rate": pick([0.02, 0.05, 0.1, 0.2]),
                     "n_estimators": pick([50, 100, 200, 400]), "min_child_samples": pick([5, 20, 100, 500]),
                     "colsample_bytree": pick([0.3, 0.6, 1.0]), "subsample": pick([0.5, 1.0]),
                     "reg_lambda": pick([0.0, 1.0, 10.0])}
            elif fam in ("rf", "et"):
                p = {"max_depth": pick([4, 8, 16, None]), "max_features": pick(["sqrt", 0.3, 0.6]),
                     "min_samples_leaf": pick([1, 5, 50]), "n_estimators": 60}
            elif fam == "lr":
                p = {"C": float(10 ** rng.uniform(-3, 2))}
            else:
                p = {"hidden": pick([(32,), (64,), (128,), (64, 32), (128, 64)]), "alpha": pick([1e-5, 1e-4, 1e-3, 1e-2]),
                     "lr": pick([1e-3, 3e-3])}
            out.append({"id": f"{fam}{i:02d}", "family": fam, "params": p, "seed": i})
    return out


def build(c):
    fam, p = c["family"], c["params"]
    if fam == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(verbose=-1, n_jobs=1, random_state=c["seed"], subsample_freq=1, **p), False
    if fam == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_jobs=1, random_state=c["seed"], **p), False
    if fam == "et":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_jobs=1, random_state=c["seed"], **p), False
    if fam == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=p["C"], max_iter=300), True
    from sklearn.neural_network import MLPClassifier
    return MLPClassifier(hidden_layer_sizes=tuple(p["hidden"]), alpha=p["alpha"], learning_rate_init=p["lr"],
                         max_iter=30, early_stopping=True, random_state=c["seed"]), True


def auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def importances(model, fam):
    """Feature importance for tree models (gain for LightGBM, impurity for RF/ET); None otherwise."""
    if fam == "lgbm":
        g = model.booster_.feature_importance(importance_type="gain").astype(float)
    elif fam in ("rf", "et"):
        g = np.asarray(model.feature_importances_, float)
    else:
        return None
    tot = g.sum()
    return (g / tot).round(6).tolist() if tot > 0 else g.tolist()


def pauc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s, max_fpr=MAX_FPR))


def _load(cfg, net, split, ncol, rows=None):
    d = cache_dir(cfg)
    X = np.load(d / f"{net}_{split}_X.npy", mmap_mode="r")
    y = np.load(d / f"{net}_{split}_y.npy")
    t = np.load(d / f"{net}_{split}_t.npy")
    if rows is None:
        rows = np.arange(len(y))
    return np.nan_to_num(np.asarray(X[rows, :ncol], dtype=np.float32)), y[rows].astype(np.int8), t[rows]


def test_rows(cfg, net):
    y = np.load(cache_dir(cfg) / f"{net}_test_y.npy")
    rng = np.random.default_rng(SEED + 1)
    ben, att = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    ben = rng.choice(ben, min(TEST_CAP["benign"], len(ben)), replace=False)
    att = rng.choice(att, min(TEST_CAP["attack"], len(att)), replace=False)
    return np.sort(np.concatenate([ben, att]))


def init_worker():
    cfg = load_exp()
    ncol = len(feature_names(cfg.get("include_ttl", False)))
    nets = list(cfg["networks"])
    D["nets"] = nets
    for n in nets:
        X, y, _ = _load(cfg, n, "dev_fit", ncol)
        D[("fit", n)] = (X, y)
        X, y, t = _load(cfg, n, "dev_eval", ncol)
        D[("eval", n)] = (X, y, time_blocks(t, 3))
        X, y, _ = _load(cfg, n, "test", ncol, test_rows(cfg, n))
        D[("test", n)] = (X, y)


def _prep(X, scaler):
    Z = np.log1p(np.maximum(X, 0.0)).astype(np.float64)
    return scaler.transform(Z)


def job(c, train):
    t0 = time.time()
    model, needs_scale = build(c)
    X = np.vstack([D[("fit", n)][0] for n in train])
    y = np.concatenate([D[("fit", n)][1] for n in train])
    scaler = None
    if needs_scale:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = _prep(X, scaler)
    model.fit(X, y)

    def score(Xe):
        return model.predict_proba(_prep(Xe, scaler) if scaler is not None else Xe)[:, 1]

    out = {"cfg": c["id"], "train": list(train), "res": {}}
    others = [n for n in D["nets"] if n not in train]
    if len(train) == 2:
        for v in others:  # held-out source v (LOSO unit for target = the remaining network)
            Xe, ye, b = D[("eval", v)]
            s = score(Xe)
            out["res"][f"loso:{v}"] = [pauc(ye[b == k], s[b == k]) for k in range(3)]
            out["res"][f"loso_auc:{v}"] = [auc(ye[b == k], s[b == k]) for k in range(3)]
    else:
        T = others[0]
        Xs = np.vstack([D[("eval", n)][0] for n in train])
        ys = np.concatenate([D[("eval", n)][1] for n in train])
        si = score(Xs)
        out["res"]["iid"] = pauc(ys, si)
        out["res"]["iid_auc"] = auc(ys, si)
        Xt, yt = D[("test", T)]
        st = score(Xt)
        out["res"][f"target:{T}"] = pauc(yt, st)
        out["res"][f"target_auc:{T}"] = auc(yt, st)
        pred = st >= 0.5
        tp, fp = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum())
        fn = int(((~pred) & (yt == 1)).sum())
        out["res"][f"target_tpr05:{T}"] = tp / max(1, int((yt == 1).sum()))
        out["res"][f"target_fpr05:{T}"] = fp / max(1, int((yt == 0).sum()))
        out["res"][f"target_f105:{T}"] = 2 * tp / max(1, 2 * tp + fp + fn)
        out["importance"] = importances(model, c["family"])
        save = os.environ.get("C2_SAVE")
        if save:
            np.save(Path(save) / f"{c['id']}_{T}.npy", st.astype(np.float32))
    out["seconds"] = time.time() - t0
    return out


def _run_one(c, train):
    try:
        return job(c, train)
    except Exception as e:  # keep the run alive; report the failure
        return {"cfg": c["id"], "train": list(train), "error": repr(e)[:300]}


def spearman_ci(x, y, n_boot=2000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return float("nan"), float("nan"), float("nan"), int(len(x))
    rho = stats.spearmanr(x, y).correlation
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        r = stats.spearmanr(x[i], y[i]).correlation
        if np.isfinite(r):
            bs.append(r)
    if not bs:  # constant input (e.g. every config scores the same): rho undefined
        return float(rho), float("nan"), float("nan"), int(len(x))
    return float(rho), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), int(len(x))


def analyse(rows, cfgs, nets):
    fam = {c["id"]: c["family"] for c in cfgs}
    R = {}
    for r in rows:
        if "error" not in r:
            R[(r["cfg"], tuple(sorted(r["train"])))] = r["res"]
    rep = {"targets": {}}
    for T in nets:
        S = [n for n in nets if n != T]
        recs = []
        for c in cfgs:
            units = []
            for v in S:
                pair = tuple(sorted(x for x in S if x != v))
                u = R.get((c["id"], pair), {}).get(f"loso:{v}")
                if u is None:
                    units = None
                    break
                units += u
            full = R.get((c["id"], tuple(sorted(S))), {})
            if units is None or f"target:{T}" not in full:
                continue
            recs.append({"cfg": c["id"], "family": fam[c["id"]], "loso": float(np.nanmean(units)),
                         "iid": full["iid"], "target": full[f"target:{T}"]})
        if not recs:
            continue
        lo = np.array([x["loso"] for x in recs])
        tg = np.array([x["target"] for x in recs])
        iid = np.array([x["iid"] for x in recs])
        order = np.argsort(-lo)
        top10 = tg[order[:10]]
        spread = float(np.quantile(tg, 0.9) - np.quantile(tg, 0.1))
        within = {}
        for f in FAMILIES:
            idx = [i for i, x in enumerate(recs) if x["family"] == f]
            if len(idx) >= 15:
                within[f] = spearman_ci(lo[idx], tg[idx])
        rep["targets"][T] = {
            "n": len(recs), "rho_loso": spearman_ci(lo, tg), "rho_iid": spearman_ci(iid, tg),
            "kendall_loso": float(stats.kendalltau(lo, tg).correlation),
            "within_family": within, "top10_mean_target": float(top10.mean()), "all_mean_target": float(tg.mean()),
            "top1": {"cfg": recs[order[0]]["cfg"], "target": float(tg[order[0]]), "loso": float(lo[order[0]])},
            "oracle": {"cfg": recs[int(np.argmax(tg))]["cfg"], "target": float(tg.max())},
            "target_p10_p50_p90": [float(np.quantile(tg, q)) for q in (0.1, 0.5, 0.9)], "spread": spread,
            "loso_p10_p50_p90": [float(np.quantile(lo, q)) for q in (0.1, 0.5, 0.9)],
            "informative": spread >= 0.01, "records": recs,
        }
    tv = [v for v in rep["targets"].values() if v["informative"]]
    a = sum(1 for v in tv if v["rho_loso"][0] < 0 and v["rho_loso"][2] < 0)
    b = sum(1 for v in tv if v["top10_mean_target"] < v["all_mean_target"])
    cnt = sum(1 for v in tv if sum(1 for f in ("lgbm", "rf", "mlp") if f in v["within_family"]
                                     and v["within_family"][f][0] < 0) >= 2)
    rep["gates"] = {"C2a": {"pass": a >= 2, "n": a}, "C2b": {"pass": b >= 2, "n": b}, "C2c": {"pass": cnt >= 2, "n": cnt},
                    "n_informative_targets": len(tv)}
    g = rep["gates"]
    if not g["C2a"]["pass"]:
        rep["decision"] = "C2 does NOT hold for standard models"
    elif not g["C2c"]["pass"]:
        rep["decision"] = "C2 holds only between model families"
    elif not g["C2b"]["pass"]:
        rep["decision"] = "C2 correlation holds but top-10 selection is not worse than random - partial"
    else:
        rep["decision"] = "C2 HOLDS for standard models (C2a, C2b, C2c pass)"
    return rep


def render(rep, nets):
    f = lambda x, d=4: "nan" if x is None or not np.isfinite(x) else f"{x:.{d}f}"  # noqa: E731
    g = rep["gates"]
    L = ["# C2 check: source validation vs target pAUC@FPR<=1% (standard models)", "",
         f"**DECISION: {rep['decision']}**", "",
         f"- C2a rho(LOSO, target) < 0 with CI upper < 0 in >= 2/4: {'PASS' if g['C2a']['pass'] else 'FAIL'} ({g['C2a']['n']})",
         f"- C2b top-10 by LOSO below the all-config mean in >= 2/4: {'PASS' if g['C2b']['pass'] else 'FAIL'} ({g['C2b']['n']})",
         f"- C2c negative within >= 2 of (lgbm, rf, mlp) in >= 2/4: {'PASS' if g['C2c']['pass'] else 'FAIL'} ({g['C2c']['n']})",
         f"- informative targets (p90-p10 of target pAUC >= 0.01): {g['n_informative_targets']}/4", "",
         "| target | n | rho LOSO [95% CI] | rho pooled-source | Kendall | top-10 mean / all mean | top-1 (target) | oracle | target p10/p50/p90 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for T in nets:
        v = rep["targets"].get(T)
        if not v:
            continue
        r, ri = v["rho_loso"], v["rho_iid"]
        L.append(f"| {T} | {v['n']} | {f(r[0], 3)} [{f(r[1], 3)}, {f(r[2], 3)}] | {f(ri[0], 3)} [{f(ri[1], 3)}, {f(ri[2], 3)}] | "
                 f"{f(v['kendall_loso'], 3)} | {f(v['top10_mean_target'])} / {f(v['all_mean_target'])} | "
                 f"{v['top1']['cfg']} ({f(v['top1']['target'])}) | {v['oracle']['cfg']} ({f(v['oracle']['target'])}) | "
                 + "/".join(f(x) for x in v["target_p10_p50_p90"]) + " |")
    L += ["", "## Within-family rho(LOSO, target)", "", "| target | " + " | ".join(FAMILIES) + " |",
          "|---|" + "---|" * len(FAMILIES)]
    for T in nets:
        v = rep["targets"].get(T)
        if not v:
            continue
        L.append(f"| {T} | " + " | ".join(
            (f"{f(v['within_family'][k][0], 2)} [{f(v['within_family'][k][1], 2)}, {f(v['within_family'][k][2], 2)}]"
             if k in v["within_family"] else "-") for k in FAMILIES) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="c2")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="configs per family (timing run)")
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    cfg = load_exp()
    nets = list(cfg["networks"])
    cfgs = configs()
    if a.limit:
        seen = {}
        cfgs = [c for c in cfgs if seen.setdefault(c["family"], []).append(c) or len(seen[c["family"]]) <= a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw.jsonl"
    if not a.analyze_only:
        sd = out / "scores"
        sd.mkdir(exist_ok=True)
        os.environ["C2_SAVE"] = str(sd.resolve())  # inherited by the worker processes
        for n in nets:
            mp = sd / f"_meta_{n}.npz"
            if not mp.exists():
                d = cache_dir(cfg)
                rows_ = test_rows(cfg, n)
                np.savez(mp, rows=rows_, y=np.load(d / f"{n}_test_y.npy")[rows_],
                         a=np.load(d / f"{n}_test_a.npy")[rows_], t=np.load(d / f"{n}_test_t.npy")[rows_])
    done = set()
    rows = []
    if raw.exists():
        for ln in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            rows.append(r)
            if "error" not in r:
                done.add((r["cfg"], tuple(sorted(r["train"]))))
    if not a.analyze_only:
        trains = [tuple(sorted(p)) for p in itertools.combinations(nets, 2)] + \
                 [tuple(sorted(p)) for p in itertools.combinations(nets, 3)]
        jobs = [(c, t) for c in cfgs for t in trains if (c["id"], t) not in done]
        rng = np.random.default_rng(1)
        jobs = [jobs[i] for i in rng.permutation(len(jobs))]
        print(f"[c2] {len(cfgs)} configs x {len(trains)} training sets: {len(jobs)} jobs to run "
              f"({len(done)} already done), {a.workers} workers", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker) as ex, \
                open(raw, "a", encoding="utf-8") as fh:
            futs = [ex.submit(_run_one, c, t) for c, t in jobs]
            for k, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                rows.append(r)
                fh.write(json.dumps(r, default=float) + "\n")
                fh.flush()
                if "error" in r:
                    print(f"[c2] ERROR {r['cfg']} {r['train']}: {r['error']}", flush=True)
                if k % 50 == 0 or k == len(jobs):
                    el = time.time() - t0
                    print(f"[c2 {el / 60:5.1f} min] {k}/{len(jobs)} jobs | ETA {el / k * (len(jobs) - k) / 60:.0f} min",
                          flush=True)
    rep = analyse(rows, cfgs, nets)
    rep["limit"] = a.limit
    (out / "results.json").write_text(json.dumps(rep, indent=1, default=float))
    md = render(rep, nets)
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
