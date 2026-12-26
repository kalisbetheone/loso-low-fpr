"""Post hoc: top-k by LOSO per single seed, both scorings, against random sets and random sets of the same family mix;
few-label results per draw.   python -m tools.c2_reanalysis -> c2/phase8/reanalysis.{json,md}"""
import json

import numpy as np

from tools.c2_n123 import FAM, F, OUT, RUNS, holm, load, pvals
from tools.c2_n5_report import FAMS, View
from tools.c2_phase2 import tpr_of

N, KS = 20000, (1, 10)
rng, res, P = np.random.default_rng(20261225), {}, {}
for T in RUNS:
    fam = "nf" if T in FAMS["nf"][1] else "ext"
    for s in range(3):
        x, v = load(T, s), View(f"{fam}_s{s}", fam)
        t = 100 * tpr_of(x["t"])
        for how, L in (("blocks", x["loso"]), ("whole", v.loso(T)[0])):
            o = np.argsort(-L, kind="stable")
            for k in KS:
                real = float(t[o[:k]].mean())
                any_ = t[rng.random((N, len(t))).argpartition(k, axis=1)[:, :k]].mean(1)
                fd = np.zeros(N)
                for f in F:
                    m, n = np.flatnonzero(FAM == f), int((FAM[o[:k]] == f).sum())
                    if n:
                        fd += t[m][rng.random((N, len(m))).argsort(1)[:, :n]].sum(1)
                fd /= k
                res[f"{T}/{how}/{k}/{s}"] = {"real": real, "mean": float(t.mean()), "best": float(t.max()), "family_mean": float(fd.mean())}
                P.setdefault((how, k, s, "any"), {})[T] = pvals(real, t, any_)
                P.setdefault((how, k, s, "family"), {})[T] = pvals(real, t, fd)
H = {c: holm(p) for c, p in P.items()}
md = ["# Reanalysis (post hoc)", "", "Detection (%) per single seed 0/1/2. Better or worse = Holm p < 0.05 over six targets, same direction in all three seeds.", "",
      "| target | scoring | k | chosen by LOSO | mean of 200 | same family mix | best | Holm p, any | Holm p, same mix | against any | against same mix |", "|" + "---|" * 11]
verd = {}
for how in ("blocks", "whole"):
    for k in KS:
        for T in RUNS:
            q = [res[f"{T}/{how}/{k}/{s}"] for s in range(3)]
            out = []
            for ref, key in (("any", "mean"), ("family", "family_mean")):
                sg = [0 if H[(how, k, s, ref)][T] >= 0.05 else int(np.sign(q[s]["real"] - q[s][key])) for s in range(3)]
                out.append("better" if sg == [1] * 3 else "worse" if sg == [-1] * 3 else "unclear")
            verd[f"{T}/{how}/{k}"] = out
            j = lambda c: " / ".join(f"{a[c]:.1f}" for a in q)  # noqa: E731
            h = lambda r: " / ".join(f"{H[(how, k, s, r)][T]:.3f}" for s in range(3))  # noqa: E731
            md.append(f"| {T} | {how} | {k} | {j('real')} | {j('mean')} | {j('family_mean')} | {j('best')} | {h('any')} | {h('family')} | {out[0]} | {out[1]} |")
R = [json.loads(q) for q in (OUT / "label_train.jsonl").read_text().splitlines()]
md += ["", "## Few labels, 30 draws per cell (labels early, test late). Chance = 0.5%", "",
       "| target | labels | how | median [10%, 90%] | draws without an attack | draws above LOSO top-1 and above chance | draws above the best of 200 |", "|" + "---|" * 7]
few = {}
for T in ("insdn", "usb", "cic17", "unsw", "ton"):
    for m in (100, 500):
        for w in ("random", "kmeans"):
            q = [r for r in R if (r["T"], r["setup"], r["m"]) == (T, "late", m)]
            d, l, b = (np.array([f(r) for r in q]) for f in (lambda r: r["det"][w], lambda r: r["loso1"], lambda r: r["best"]))
            c = {"median": float(np.median(d)), "p10": float(np.percentile(d, 10)), "p90": float(np.percentile(d, 90)), "none": float(np.mean([r["found"][w] == 0 for r in q])),
                 "win": float(np.mean(d > np.maximum(l, 0.5) + 0.1)), "win_best": float(np.mean(d > b))}
            few[f"{T}/{m}/{w}"] = c
            md.append(f"| {T} | {m} | {w} | {c['median']:.1f} [{c['p10']:.1f}, {c['p90']:.1f}] | {c['none']:.0%} | {c['win']:.0%} | {c['win_best']:.0%} |")
(OUT / "reanalysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
(OUT / "reanalysis.json").write_text(json.dumps({"cells": res, "holm": {"/".join(map(str, c)): h for c, h in H.items()}, "verdict": verd, "few": few}, indent=1))
