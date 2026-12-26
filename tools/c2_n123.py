"""N1-N3 (post hoc, stored scores only): model-family mix, construction of the LOSO score, top-k and regret.

    python -m tools.c2_n123        -> c2/phase8/n123.json, c2/phase8/n123.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tools.c2_check import FAMILIES, configs
from tools.c2_phase2 import load_rows, tpr_of

OUT, B, DRAWS = Path("c2/phase8"), 2000, 200_000
CF = configs()
IDS = [c["id"] for c in CF]
FAM = np.array([c["family"] for c in CF])
F = list(FAMILIES)
CL = np.unique([c["family"] + json.dumps(c["params"], sort_keys=True, default=str) for c in CF], return_inverse=True)[1]
RUNS = {**{T: ("c2/phase6", ["cic17", "hikari", "insdn", "usb"]) for T in ("insdn", "usb", "hikari", "cic17")},
        **{T: ("c2/phase5", ["unsw", "ton", "bot", "cic18"]) for T in ("unsw", "ton")}}


def wrank(x, w):
    u, k = np.unique(x, return_inverse=True)
    m = np.bincount(k, weights=w, minlength=len(u))
    return (np.cumsum(m) - m / 2)[k]


def wrho(x, y, w):
    """Spearman correlation with configuration weights (mid-ranks for ties)."""
    a, b = wrank(x, w), wrank(y, w)
    s = w.sum()
    a, b = a - (w * a).sum() / s, b - (w * b).sum() / s
    d = np.sqrt((w * a * a).sum() * (w * b * b).sum())
    return float((w * a * b).sum() / d) if d > 0 else float("nan")


def boot_counts(rng):
    """Resample hyperparameter clusters within each family; returns B x 200 counts."""
    cnt = np.zeros((B, len(IDS)))
    for f in F:
        c = np.unique(CL[FAM == f])
        n = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=B)
        lut = np.zeros((B, CL.max() + 1))
        lut[:, c] = n
        m = FAM == f
        cnt[:, m] = lut[:, CL[m]]
    return cnt


CNT = boot_counts(np.random.default_rng(20261223))


def ci(x, y, base):
    d = []
    for c in CNT:
        w = c * base
        if base is EQ:
            for f in F:  # families keep equal weight after resampling
                m = FAM == f
                w[m] /= w[m].sum()
        k = w > 0
        d.append(wrho(x[k], y[k], w[k]))
    return [wrho(x[base > 0], y[base > 0], base[base > 0]), *map(float, np.nanpercentile(d, [2.5, 97.5]))]


EQ = np.array([1 / np.sum(FAM == f) for f in F for _ in range(FAMILIES[f])])
ONE = np.ones(len(IDS))
s3 = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
TOPK = (1, 5, 10, 20)


def load(T, s):
    ph, nets = RUNS[T]
    R, S = load_rows(Path(f"{ph}/p2_s{s}/raw.jsonl")), [n for n in nets if n != T]
    pair = lambda v: tuple(sorted(n for n in S if n != v))  # noqa: E731
    u = np.array([[R[(i, pair(v))]["res"][f"loso:{v}"] for v in S] for i in IDS], float)  # cfg x net x block
    full = [R[(i, tuple(sorted(S)))]["res"] for i in IDS]
    two = np.array([[np.nanmean(R[(i, pair(v))]["res"].get(f"loso:{T}", [np.nan] * 3)) for v in S] for i in IDS], float) \
        if ph.endswith("6") else None
    return {"S": S, "u": u, "net": np.nanmean(u, 2), "loso": np.nanmean(u.reshape(len(IDS), -1), 1),
            "units": int((~np.isnan(u[0])).sum()), "unit_by_net": (~np.isnan(u[0])).sum(1).tolist(),
            "t": np.array([r[f"target:{T}"] for r in full]), "auc": np.array([r[f"target_auc:{T}"] for r in full]), "two": two}


def pvals(real, d, draw):
    """Two-sided p-value of a mean against random draws."""
    return float(min(1, 2 * min(np.mean(draw <= real + 1e-12), np.mean(draw >= real - 1e-12))))


def holm(p):
    o, out, run = sorted(p, key=p.get), {}, 0
    for i, k in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[k]))
        out[k] = run
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    res = {}
    for T in RUNS:
        r = res[T] = {"seeds": []}
        D = [load(T, s) for s in (0, 1, 2)]
        for x in D:
            L, t, tp = x["loso"], x["t"], 100 * tpr_of(x["t"])
            o = np.argsort(-L, kind="stable")
            top = FAM[o[:10]]
            q = {"units": x["units"], "unit_by_net": dict(zip(x["S"], x["unit_by_net"])),
                 "base": ci(L, t, ONE), "equal": ci(L, t, EQ), "drop": {f: ci(L, t, (FAM != f) * 1.0) for f in F},
                 "family_mean": {f: float(tp[FAM == f].mean()) for f in F}, "auc_below_half": {f: float((x["auc"][FAM == f] < 0.5).mean()) for f in F},
                 "top10_family": {f: int((top == f).sum()) for f in F}, "mean": float(tp.mean()), "best": float(tp.max()),
                 "top10_expected": float(np.mean([tp[FAM == f].mean() for f in top])),
                 "topk": {k: float(tp[o[:k]].mean()) for k in TOPK}, "good_all": float((tp >= 20).mean()), "good_top10": float((tp[o[:10]] >= 20).mean())}
            z = (x["net"] - x["net"].mean(0)) / np.where(x["net"].std(0) > 0, x["net"].std(0), 1)
            rules = {"net_mean": x["net"].mean(1), "rank_mean": np.mean([rankdata(c) for c in x["net"].T], 0), "z_mean": z.mean(1)}
            q["rules"] = {k: {"rho": ci(v, t, ONE), "equal": wrho(v, t, EQ), "top10": float(tp[np.argsort(-v, kind="stable")[:10]].mean())} for k, v in rules.items()}
            q["drop_net"] = {v: wrho(np.nanmean(np.delete(x["u"], j, 1).reshape(len(IDS), -1), 1), t, ONE) for j, v in enumerate(x["S"])}
            if x["two"] is not None:
                q["retrain"] = {"loso_vs_two": wrho(L, x["two"].mean(1), ONE), "loso_vs_three": q["base"][0],
                                "by_net": {v: [wrho(x["net"][:, j], x["two"][:, j], ONE), wrho(x["net"][:, j], t, ONE), wrho(x["two"][:, j], t, ONE)] for j, v in enumerate(x["S"])}}
            r["seeds"].append(q)
        L, tp = np.mean([x["loso"] for x in D], 0), np.mean([100 * tpr_of(x["t"]) for x in D], 0)
        o = np.argsort(-L, kind="stable")
        p = r["pooled"] = {"mean": float(tp.mean()), "best": float(tp.max()), "topk": {}, "p": {}, "p_family": {}}
        for k in TOPK:
            real = float(tp[o[:k]].mean())
            idx = rng.random((DRAWS // 10, len(IDS))).argpartition(k, axis=1)[:, :k]
            fd = np.zeros(DRAWS // 10)
            for f in F:  # same family counts as the selected set
                m, n = np.flatnonzero(FAM == f), int((FAM[o[:k]] == f).sum())
                if n:
                    fd += tp[m][rng.random((len(fd), len(m))).argsort(1)[:, :n]].sum(1)
            p["topk"][k], p["p"][k], p["p_family"][k] = real, pvals(real, tp, tp[idx].mean(1)), pvals(real, tp, fd / k)
    for k in TOPK:
        for key in ("p", "p_family"):
            h = holm({T: res[T]["pooled"][key][k] for T in res})
            for T in res:
                res[T]["pooled"].setdefault(key + "_holm", {})[k] = h[T]
    (OUT / "n123.json").write_text(json.dumps(res, indent=1))
    W = ["# N1-N3 (post hoc; unique flows)", "", "## N1: rho by family mix (seeds 0 / 1 / 2)", "", "| target | as is | equal families | " + " | ".join("no " + f for f in F) + " |", "|" + "---|" * 8]
    for T, r in res.items():
        W.append(f"| {T} | " + " | ".join("<br>".join(s3(g(q)) for q in r["seeds"]) for g in [lambda q: q["base"], lambda q: q["equal"]] + [(lambda q, f=f: q["drop"][f]) for f in F]) + " |")
    W += ["", "| target | top-10 families | mean | expected from families | top-10 | family part | within part | AUC<0.5 (lr) |", "|" + "---|" * 8]
    for T, r in res.items():
        for q in r["seeds"]:
            W.append(f"| {T} | {({k: v for k, v in q['top10_family'].items() if v})} | {q['mean']:.1f} | {q['top10_expected']:.1f} | {q['topk'][10]:.1f} | {q['top10_expected'] - q['mean']:+.1f} | {q['topk'][10] - q['top10_expected']:+.1f} | {q['auc_below_half']['lr']:.2f} |")
    W += ["", "## N2: construction of the score", "", "| target | units with attacks | paper | network mean | rank mean | z mean | rank mean, equal families | without one network | LOSO vs two-source models on target (dev_eval) |", "|" + "---|" * 9]
    for T, r in res.items():
        for q in r["seeds"]:
            W.append(f"| {T} | {q['units']} {q['unit_by_net']} | {s3(q['base'])} | " + " | ".join(s3(q["rules"][k]["rho"]) for k in ("net_mean", "rank_mean", "z_mean")) + f" | {q['rules']['rank_mean']['equal']:+.2f} | {({k: round(v, 2) for k, v in q['drop_net'].items()})} | {q['retrain']['loso_vs_two'] if 'retrain' in q else float('nan'):+.2f} |")
    W += ["", "Per held-out network v: rho(v, T) same two-source model / rho(v, three-source T) / rho(two-source T, three-source T)", ""]
    for T, r in res.items():
        for i, q in enumerate(r["seeds"]):
            if "retrain" in q:
                W.append(f"- {T} seed {i}: " + "; ".join(f"{v} " + " / ".join(f"{z:+.2f}" for z in a) for v, a in q["retrain"]["by_net"].items()))
    W += ["", "## N3: scores averaged over three seeds; two-sided p, Holm over six targets", "", "| target | k | selected | mean of 200 | best | regret | regret of a random choice | p | Holm | p, same families | Holm |", "|" + "---|" * 11]
    for T, r in res.items():
        p = r["pooled"]
        for k in TOPK:
            W.append(f"| {T} | {k} | {p['topk'][k]:.1f} | {p['mean']:.1f} | {p['best']:.1f} | {p['best'] - p['topk'][k]:.1f} | {p['best'] - p['mean']:.1f} | {p['p'][k]:.4f} | {p['p_holm'][k]:.4f} | {p['p_family'][k]:.4f} | {p['p_family_holm'][k]:.4f} |")
    W += ["", "| target | seed | top-1 | top-5 | top-10 | top-20 | mean | share >= 20% all / top-10 |", "|" + "---|" * 8]
    for T, r in res.items():
        for i, q in enumerate(r["seeds"]):
            W.append(f"| {T} | {i} | " + " | ".join(f"{q['topk'][k]:.1f}" for k in TOPK) + f" | {q['mean']:.1f} | {q['good_all']:.2f} / {q['good_top10']:.2f} |")
    (OUT / "n123.md").write_text("\n".join(W) + "\n", encoding="utf-8")
    print("\n".join(W))


if __name__ == "__main__":
    main()
