"""which flows to label before training, labels early and test late.

    python -m tools.c2_label_train [--workers 6] [--time]   -> c2/phase8/label_train.jsonl (resumes), then the verdict
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
import tools.c2_e_run as E  # noqa: E402
from lono.common import cache_dir, load_exp, load_split  # noqa: E402
from lono.features import feature_names  # noqa: E402
from tools.c2_audit2 import load, low_priority  # noqa: E402
from tools.c2_n5_report import A1, FAMS, IDS, P8, View  # noqa: E402
from tools.c2_phase2 import fast_pauc, tpr_of  # noqa: E402
from tools.c2_rerun import _test_rows_seeded  # noqa: E402

OUT, W = P8 / "label_train.jsonl", {}
CUT = {"unsw": 0.2, "cic17": 0.5, "ton": 0.5, "insdn": None, "usb": None}
TARGETS, DRAWS = [(f, T) for f in FAMS for T in FAMS[f][1]], 10
WAYS = ["disagree", "random", "anomaly", "kmeans", "uncertainty", "single", "hybrid"]


def data(fam, T, s):
    if W.get("key") == (fam, T, s):
        return W
    cfg = load_exp(FAMS[fam][3])
    E.MASKS = Path("c2/phase5/masks" if fam == "nf" else "c2/phase6/masks")
    ncol = len(feature_names(cfg.get("include_ttl", False)))
    names = lambda split: np.array(json.loads((cache_dir(cfg) / f"{T}_{split}_a.json").read_text()))  # noqa: E731
    X, y, t = C._load(cfg, T, "dev_eval", ncol)
    r = E.protocol_rows(T, "dev_eval", y, t, "P2")
    b, p = np.flatnonzero(y[r] == 0), np.flatnonzero(y[r] == 1)
    k = min(len(p), int(round(len(b) * 0.01 / 0.99)))
    i = r[np.sort(np.r_[b, np.random.default_rng(C.SEED + 7).choice(p, k, replace=False)])]  # as in c2_n_run
    W["X"], W["y"], W["t"] = X[i], y[i].astype(int), t[i].astype(float)
    W["a"] = names("dev_eval")[load_split(cfg, T, "dev_eval", with_x=False)["a"][i]]
    base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, T)
    X, y, t = C._load(cfg, T, "test", ncol, base)
    r = E.protocol_rows(T, "test", y, t, "P2", base)
    W["Xt"], W["yt"], W["tt"] = X[r], y[r].astype(int), t[r].astype(float)
    code = load_split(cfg, T, "test", with_x=False)["a"][base][r]
    nt = names("test")
    W["at"] = nt[code]
    H, yl, _, L = load(fam, T, s, np.random.default_rng([7, s]))
    assert np.array_equal(yl, W["y"])
    v = View(f"{fam}_s{s}", fam)
    key = tuple(sorted(n for n in v.nets if n != T))
    D = [v.R[(c, key)]["test"][T] for c in IDS]  # class -> [count, detection at each FPR level]
    cl = [c for c in D[0]]
    W["cls"], W["det"] = [str(nt[int(c)]) for c in cl], 100 * np.array([[d[c][1 + A1] for c in cl] for d in D])
    W["H"], W["L"], W["Z"] = H, L, None
    W["key"] = (fam, T, s)
    return W


def split(d, T, setup, rng):
    """Pool of flows that may be labelled, and test flows."""
    ben, bent = d["y"] == 0, d["yt"] == 0
    if setup == "newtype":
        ty = sorted(set(d["a"][~ben]) & set(d["at"][~bent]))
        held = set(rng.permutation(ty)[:len(ty) // 2])
        pool = np.array([n not in held for n in d["a"]]) | ben
        return np.flatnonzero(pool), bent, np.array([n in held for n in d["at"]]) & ~bent
    if CUT[T]:
        c = np.quantile(d["t"], CUT[T])
        return np.flatnonzero(d["t"] <= c), bent & (d["tt"] > c), ~bent & (d["tt"] > c)
    a, at = np.where(ben, "benign", d["a"]), np.where(bent, "benign", d["at"])
    pool, late = np.zeros(len(a), bool), np.zeros(len(at), bool)
    for c in np.unique(at):
        q = np.quantile(np.r_[d["t"][a == c], d["tt"][at == c]], 0.5)
        pool |= (a == c) & (d["t"] <= q)
        late |= (at == c) & (d["tt"] > q)
    return np.flatnonzero(pool), bent & late, ~bent & late


def fit(X, y, seed):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(X, y)


def choose(way, d, pool, m, rng):
    """Indices (into the pool) of the flows to label."""
    X, y, H = d["X"][pool], d["y"][pool], d["H"][:, pool]
    n, h = len(pool), H.mean(0)

    def draw(w, k):
        return np.unique(rng.choice(n, k, p=w / w.sum()))

    def refine(got, rounds, k):
        for _ in range(rounds):
            u = np.zeros(n) if len(np.unique(y[got])) < 2 else np.abs(fit(X[got], y[got], int(rng.integers(1e9))).predict_proba(X)[:, 1] - 0.5)
            if not u.any():
                u = -anomaly()  # still one class only: go on with the most anomalous flows
            u[got] = np.inf
            got = np.r_[got, np.lexsort((rng.random(n), u))[:k]]
        return got

    def anomaly():
        from sklearn.ensemble import IsolationForest
        if "iso" not in memo:
            memo["iso"] = -IsolationForest(n_estimators=100, random_state=int(rng.integers(1e9)), n_jobs=1).fit(X).score_samples(X)
        return memo["iso"].copy()
    memo = {}
    if way == "disagree":
        return draw(h * (1 - h), m)
    if way == "random":
        return rng.choice(n, m, replace=False)
    if way == "anomaly":
        return np.argsort(-anomaly(), kind="stable")[:m]
    if way == "kmeans":
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.preprocessing import StandardScaler
        Z = StandardScaler().fit_transform(np.log1p(np.maximum(X, 0)).astype(np.float64))
        km = MiniBatchKMeans(m, n_init=1, batch_size=4096, random_state=int(rng.integers(1e9))).fit(Z)
        o = np.lexsort((np.linalg.norm(Z - km.cluster_centers_[km.labels_], axis=1), km.labels_))
        i = o[np.unique(km.labels_[o], return_index=True)[1]]
        rest = np.setdiff1d(np.arange(n), i)
        return np.r_[i, rng.choice(rest, m - len(i), replace=False)]
    if way == "uncertainty":
        return refine(np.argsort(-anomaly(), kind="stable")[:m // 5], 4, m // 5)
    if way == "single":
        f = np.flatnonzero(H[np.argsort(-d["L"], kind="stable")[0]])
        i = rng.choice(f, min(m, len(f)), replace=False)
        return np.r_[i, rng.choice(np.setdiff1d(np.arange(n), i), m - len(i), replace=False)]
    return refine(draw(h * (1 - h), m // 2), 2, m // 4)


def job(a):
    warnings.filterwarnings("ignore")
    fam, T, s, rep = a
    d, out, sec = data(fam, T, s), [], {}
    for setup in ("late", "newtype"):
        if setup == "late" and T not in CUT:
            continue
        rng = np.random.default_rng([20261224, TARGETS.index((fam, T)), s, rep, setup == "late"])
        pool, bt, at = split(d, T, setup, rng)
        b, p = np.flatnonzero(bt), np.flatnonzero(at)
        w = np.array([(d["at"][p] == c).sum() for c in d["cls"]], float)
        te = np.r_[rng.choice(b, min(60000, len(b)), replace=False), rng.choice(p, min(20000, len(p)), replace=False)]
        Xe, ye = d["Xt"][te], d["yt"][te]
        ref = d["det"] @ (w / w.sum())
        score = lambda q: 100 * tpr_of(fast_pauc(ye, q))  # noqa: E731
        H, y = d["H"][:, pool], d["y"][pool]
        h = H.mean(0)
        for m in (100, 500) if setup == "late" else (100,):
            r = {"T": T, "s": s, "rep": rep, "setup": setup, "m": m, "pool": len(pool), "pool_attacks": int(y.sum()), "test_attacks": len(p),
                 "loso1": float(ref[np.argsort(-d["L"], kind="stable")[0]]), "best": float(ref.max()), "mean": float(ref.mean()), "det": {}, "found": {}, "flows": {}}
            for way in WAYS:
                t0 = time.time()
                i = choose(way, d, pool, m, rng)
                r["found"][way], r["flows"][way] = int(y[i].sum()), len(np.unique(i))
                if way == "disagree":  # choose a source model with the same labels
                    u = i[y[i] == 1]
                    v = H[:, u] @ (1 / (h * (1 - h))[u]) if len(u) else np.zeros(len(H))
                    r["choose"] = float(ref[np.isclose(v, v.max())].mean())
                q = fit(d["X"][pool[i]], y[i], rep).predict_proba(Xe)[:, 1] if len(np.unique(y[i])) == 2 else np.zeros(len(ye))
                r["det"][way] = score(q.astype(np.float64))
                sec[way] = sec.get(way, 0) + time.time() - t0
            out.append(r)
    return out, sec


def report():
    R = [json.loads(x) for x in OUT.read_text().splitlines()]
    cells = {}
    for r in R:
        cells.setdefault((r["setup"], r["m"], r["T"]), []).append(r)
    if len(cells) != 16 or {len(v) for v in cells.values()} != {3 * DRAWS}:
        raise SystemExit(f"incomplete: { {k: len(v) for k, v in cells.items()} }")
    refs, tab, res = ["loso1", "choose", "best"], {}, {}
    for (su, m) in (("late", 100), ("late", 500), ("newtype", 100)):
        Ts = [T for _, T in TARGETS if (su, m, T) in cells]
        print(f"\n## {su}, m = {m}: detection (%), mean of 3 seeds x {DRAWS} draws\n\n| target | " + " | ".join(refs + WAYS) + " | attacks labelled (same order) | pool, attacks |\n|" + "---|" * (len(refs + WAYS) + 3))
        for T in Ts:
            q = cells[su, m, T]
            v = {**{k: float(np.mean([r[k] for r in q])) for k in refs}, **{w: float(np.mean([r["det"][w] for r in q])) for w in WAYS}}
            tab[f"{su}/{m}/{T}"] = v
            print(f"| {T} | " + " | ".join(f"{x:.1f}" for x in v.values()) + " | " + " ".join(f"{np.mean([r['found'][w] for r in q]):.0f}" for w in WAYS) + f" | {q[0]['pool']}, {q[0]['pool_attacks']} |")
        win = {k: sum(tab[f"{su}/{m}/{T}"]["disagree"] > tab[f"{su}/{m}/{T}"][k] for T in Ts) for k in refs + WAYS[1:]}
        n = len(Ts)
        A = win["loso1"] >= 4 and win["choose"] >= 4 and win["best"] >= 3
        B = all(win[w] >= 4 for w in WAYS[1:6])
        res[f"{su}/{m}"] = {"disagree_better_on": win, "of": n, "A": A, "B": B}
        print(f"\ndisagreement is better on (of {n}): {win}" + (f"\nA {A}, B {B} -> {'PASS' if A and B else 'ONLY A' if A else 'FAIL'}" if su == "late" else "") + (" (not the rule, m = 100 is)" if m == 500 else ""))
    (P8 / "label_train.json").write_text(json.dumps({"rule": res["late/100"], "all": res, "table": tab}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    if a.time:
        for c in (("ext", "usb", 0, 99), ("nf", "ton", 0, 99), ("ext", "hikari", 0, 99)):
            t0 = time.time()
            data(*c[:3])
            t1 = time.time()
            o, sec = job(c)
            print(c[1], "load", round(t1 - t0, 1), "job", round(time.time() - t1, 1), {k: round(v, 1) for k, v in sec.items()})
            for r in o:
                print("  ", {k: r[k] for k in ("setup", "m", "pool", "pool_attacks", "test_attacks", "flows")}, "finite", bool(np.isfinite(list(r["det"].values())).all()))
        return
    done = {(r["T"], r["s"], r["rep"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    jobs = [(f, T, s, k) for f, T in TARGETS for s in range(3) for k in range(DRAWS) if (T, s, k) not in done]
    with ProcessPoolExecutor(a.workers, initializer=low_priority) as ex, open(OUT, "a", encoding="utf-8") as fh:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            fh.write("".join(json.dumps(r) + "\n" for r in f.result()[0]))
            fh.flush()
            os.fsync(fh.fileno())
    report()


if __name__ == "__main__":
    main()
