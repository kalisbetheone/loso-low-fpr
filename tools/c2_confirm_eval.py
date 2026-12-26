"""Apply the rules of the analysis plan. Opens the sealed scores: run only when the set of new networks is final.

    LONO_EXP=configs/confirm.yaml python -m tools.c2_confirm_eval --nets cupid,rosids labels [--workers 6]   (resumes)
    LONO_EXP=configs/confirm.yaml python -m tools.c2_confirm_eval --nets cupid,rosids report
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
import tools.c2_e_run as E  # noqa: E402
from lono.common import cache_dir, load_exp, load_split  # noqa: E402
from tools.c2_audit2 import low_priority  # noqa: E402
from tools.c2_confirm_run import test_part  # noqa: E402
from tools.c2_label_train import choose, fit  # noqa: E402
from tools.c2_n123 import FAM, F, holm, pvals  # noqa: E402
from tools.c2_n5_report import IDS, ci, rho  # noqa: E402
from tools.c2_phase2 import fast_pauc, tpr_of  # noqa: E402

OUT, N, DRAWS, CHANCE, D = Path("c2/phase9"), 20000, 10, 0.5, {}
MAIN = {"random500": ("random", 500), "kmeans100": ("kmeans", 100)}


def det(y, q):
    return 100 * tpr_of(fast_pauc(y.astype(int), q))


def scores(runs, s, net):
    return np.array([np.load(runs / f"s{s}" / net / f"{i}.npy") for i in IDS])


def detections(net):
    """Detection (%) of every configuration, three seeds: from the score vectors, or from pool_input.npz where these are not at hand."""
    if (OUT / "runs/s0" / net).exists():
        return np.array([[det(y, q) for q in scores(OUT / "runs", s, net)] for s in range(3) for y in [test_part(net, s)[1]]])
    with np.load(OUT / "pool_input.npz") as z:
        return z[f"t/{net}"]


def frozen(how, s):
    return np.array(json.loads((OUT / "frozen_loso.json").read_text())[f"{how}/{s}"]["score"])


def part1(nets, runs):
    """H1: top-10 of the frozen ranking against ten random configurations."""
    det_all = {(T, s): np.array([det(y, q) for q in S]) for T in nets for s in range(3)
               for y, S in [(test_part(T, s)[1], scores(runs, s, T))]}
    signal = {T: all(det_all[T, s].max() >= 10 and det_all[T, s].mean() >= 2 for s in range(3)) for T in nets}
    rng, res = np.random.default_rng(20261226), {"signal": signal}
    for how in ("whole", "blocks"):
        for k in (10, 1):
            P, cell = {}, {}
            for T in nets:
                for s in range(3):
                    t, o = det_all[T, s], np.argsort(-frozen(how, s), kind="stable")
                    real, anyd = float(t[o[:k]].mean()), t[rng.random((N, len(t))).argpartition(k, axis=1)[:, :k]].mean(1)
                    fd = np.zeros(N)
                    for f in F:
                        m, n = np.flatnonzero(FAM == f), int((FAM[o[:k]] == f).sum())
                        if n:
                            fd += t[m][rng.random((N, len(m))).argsort(1)[:, :n]].sum(1)
                    fd /= k
                    cell[f"{T}/{s}"] = {"loso": real, "mean": float(t.mean()), "best": float(t.max()), "same_mix": float(fd.mean()),
                                        "rho": ci(*rho(frozen(how, s), t)), "p": pvals(real, t, anyd), "p_mix": pvals(real, t, fd)}
                    if signal[T]:
                        P.setdefault(("p", s), {})[T], P.setdefault(("p_mix", s), {})[T] = cell[f"{T}/{s}"]["p"], cell[f"{T}/{s}"]["p_mix"]
            for (p, s), v in P.items():
                for T, h in holm(v).items():
                    cell[f"{T}/{s}"][p.replace("p", "holm", 1)] = h
            res[f"{how}/{k}"] = {"cells": cell, "useful_on": [T for T in nets if signal[T] and all(
                cell[f"{T}/{s}"]["loso"] > cell[f"{T}/{s}"]["mean"] and cell[f"{T}/{s}"]["holm"] < 0.05 for s in range(3))]}
    ns, u = sum(signal.values()), len(res["whole/10"]["useful_on"])
    res["H1"] = "inconclusive" if ns < 2 else "refuted" if u >= 2 else "holds" if u == 0 or ns >= 3 else "mixed"
    return res


def data(net, s, runs):
    if D.get("key") != (net, s):
        cfg = load_exp()
        X, y, t = C._load(cfg, net, "dev_eval", 39)
        r = E.protocol_rows(net, "dev_eval", y, t, "P2")
        nm = lambda sp: np.array(json.loads((cache_dir(cfg) / f"{net}_{sp}_a.json").read_text()))  # noqa: E731
        D.update(X=X[r], y=y[r].astype(int), t=t[r].astype(float), a=nm("dev_eval")[load_split(cfg, net, "dev_eval", with_x=False)["a"][r]])
        Xt, yt, tt, rows = test_part(net, s)
        D.update(Xt=Xt, yt=yt.astype(int), tt=tt.astype(float), at=nm("test")[load_split(cfg, net, "test", with_x=False)["a"][rows]])
        D["S"], D["key"] = scores(runs, s, net), (net, s)
    return D


def mix(y, share, seed):
    """Positions giving the wanted share of attacks (fixed draw, as in c2_label_train.data)."""
    b, p = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    k = min(len(p), int(round(len(b) * share / (1 - share))))
    return np.sort(np.r_[b, np.random.default_rng(seed).choice(p, k, replace=False)])


def cut(d, i):
    """Early half to label, late half to test: by calendar if enough attacks on both sides, else within each class."""
    t, y, a = d["t"][i], d["y"][i], d["a"][i]
    c = np.quantile(t, 0.5)
    if (y[t <= c] == 1).sum() >= 10 and ((d["yt"] == 1) & (d["tt"] > c)).sum() >= 1000 and ((d["yt"] == 0) & (d["tt"] > c)).sum() >= 1000:
        return i[t <= c], d["tt"] > c, "calendar"
    pool, late = np.zeros(len(i), bool), np.zeros(len(d["at"]), bool)
    for k in np.unique(d["at"]):
        q = np.quantile(np.r_[t[a == k], d["tt"][d["at"] == k]], 0.5)
        pool |= (a == k) & (t <= q)
        late |= (d["at"] == k) & (d["tt"] > q)
    return i[pool], late, "within class"


def label_job(a):
    warnings.filterwarnings("ignore")
    net, s, rep, runs = a
    d, out = data(net, s, Path(runs)), []
    top = int(np.argsort(-frozen("whole", s), kind="stable")[0])
    types = sorted(set(d["a"][d["y"] == 1]))
    for case in ("main", "noise5", "rare", "newtype"):
        if case == "newtype" and len(types) < 3:
            continue
        rng = np.random.default_rng([20261226, sum(map(ord, net)), s, rep, ("main", "noise5", "rare", "newtype").index(case)])
        i = mix(d["y"], 0.001 if case == "rare" else 0.01, C.SEED + 7)
        if case == "newtype":
            held = set(rng.permutation(types)[:len(types) // 2])
            pool, te, how = i[~np.isin(d["a"][i], list(held))], (d["yt"] == 0) | np.isin(d["at"], list(held)), "unseen types"
        else:
            pool, te, how = cut(d, i)
        te = np.flatnonzero(te)
        b, p = te[d["yt"][te] == 0], te[d["yt"][te] == 1]
        te = np.r_[rng.choice(b, min(60000, len(b)), replace=False), rng.choice(p, min(20000, len(p)), replace=False)]
        ye, Xe = d["yt"][te], d["Xt"][te]
        ref = np.array([det(ye, q[te]) for q in d["S"]])  # exact, on the same test flows
        W = {"X": d["X"], "y": d["y"], "H": np.zeros((1, len(d["y"])), bool)}
        for name, (way, m) in MAIN.items():
            j = pool[choose(way, W, pool, m, rng)]
            lab = d["y"][j].copy()
            if case == "noise5":
                f = rng.random(m) < 0.05
                lab[f] = 1 - lab[f]
            q = fit(d["X"][j], lab, rep).predict_proba(Xe)[:, 1] if len(np.unique(lab)) == 2 else np.zeros(len(ye))
            out.append({"net": net, "s": s, "rep": rep, "case": case, "way": name, "split": how, "pool": len(pool), "pool_attacks": int(d["y"][pool].sum()),
                        "test": [len(b), len(p)], "found": int(d["y"][j].sum()), "det": det(ye, q), "loso1": float(ref[top]), "best": float(ref.max())})
    return out


def part2(nets, R, signal):
    res = {}
    for case in ("main", "noise5", "rare", "newtype"):
        for w in MAIN:
            for T in nets:
                q = [r for r in R if (r["net"], r["case"], r["way"]) == (T, case, w)]
                if not q:
                    continue
                if len(q) != 3 * DRAWS:
                    raise SystemExit(f"incomplete {T} {case} {w}: {len(q)}")
                v, l, b = (np.array([r[k] for r in q]) for k in ("det", "loso1", "best"))
                win = float(np.mean(v > np.maximum(l, CHANCE + 1e-6)))
                res[f"{case}/{w}/{T}"] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "win": win,
                                          "loso1": float(np.median(l)), "best": float(np.median(b)), "no_attack": float(np.mean([r["found"] == 0 for r in q])),
                                          "split": q[0]["split"], "pass": bool(win >= 0.9 and np.median(v) > np.median(b))}
    for w in MAIN:
        k = sum(signal[T] and res[f"main/{w}/{T}"]["pass"] for T in nets)
        res[f"H2/{w}"] = "holds" if k >= 2 else "does not hold"
    return res


def report(nets, runs, raw, out):
    h1 = part1(nets, runs)
    h2 = part2(nets, [json.loads(x) for x in raw.read_text().splitlines()], h1["signal"])
    L = ["# Confirmation on new networks (rules: the analysis plan)", "", f"Networks with signal: {h1['signal']}", "",
         "Detection (%), seeds 0 / 1 / 2.", "", "| network | scoring | k | LOSO | mean of 200 | same mix | best | rho, seed 0 | rho, seed 1 | rho, seed 2 | Holm p | Holm p, same mix |", "|" + "---|" * 12]
    for key in ("whole/10", "whole/1", "blocks/10", "blocks/1"):
        for T in nets:
            c = [h1[key]["cells"][f"{T}/{s}"] for s in range(3)]
            j = lambda f, z=".1f": " / ".join(format(x[f], z) if f in x else "-" for x in c)  # noqa: E731, B023
            how, k = key.split("/")
            L.append(f"| {T} | {how} | {k} | {j('loso')} | {j('mean')} | {j('same_mix')} | {j('best')} | " + " | ".join(f"{x['rho'][0]:+.2f} [{x['rho'][1]:+.2f}, {x['rho'][2]:+.2f}]" for x in c) + f" | {j('holm', '.3f')} | {j('holm_mix', '.3f')} |")
    L += ["", f"LOSO useful on (whole, top-10): {h1['whole/10']['useful_on']} -> **H1 {h1['H1']}**", "",
          "| case | labels | network | split | median [10%, 90%] | LOSO top-1 | best of 200 | draws above LOSO and chance | draws without an attack | pass |", "|" + "---|" * 10]
    for k, v in h2.items():
        if k.startswith("H2"):
            continue
        case, w, T = k.split("/")
        L.append(f"| {case} | {w} | {T} | {v['split']} | {v['median']:.1f} [{v['p10']:.1f}, {v['p90']:.1f}] | {v['loso1']:.1f} | {v['best']:.1f} | {v['win']:.0%} | {v['no_attack']:.0%} | {'yes' if v['pass'] else 'no'} |")
    L += ["", f"**H2: random 500 {h2['H2/random500']}; k-means 100 {h2['H2/kmeans100']}** (only the main case counts)"]
    (out / "confirm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "confirm.json").write_text(json.dumps({"part1": h1, "part2": h2}, indent=1))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["labels", "report"])
    ap.add_argument("--nets", required=True)
    ap.add_argument("--runs", default="c2/phase9/runs")
    ap.add_argument("--out", default="c2/phase9")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    nets, out = a.nets.split(","), Path(a.out)
    raw = out / "labels.jsonl"
    if a.what == "report":
        return report(nets, Path(a.runs), raw, out)
    done = {(r["net"], r["s"], r["rep"]) for r in map(json.loads, raw.read_text().splitlines())} if raw.exists() else set()
    jobs = [(n, s, k, a.runs) for n in nets for s in range(3) for k in range(DRAWS) if (n, s, k) not in done]
    with ProcessPoolExecutor(a.workers, initializer=low_priority) as ex, open(raw, "a", encoding="utf-8") as fh:
        for f in as_completed([ex.submit(label_job, j) for j in jobs]):
            fh.write("".join(json.dumps(r) + "\n" for r in f.result()))
            fh.flush()


if __name__ == "__main__":
    main()
