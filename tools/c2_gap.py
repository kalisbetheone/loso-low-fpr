"""Post hoc: seed-pooled test of LOSO top-10 and the gap decomposition for all nine targets, both scorings.

    LONO_EXP=configs/confirm.yaml python -m tools.c2_gap   -> c2/phase9/gap.{md,json}
"""
import json
from pathlib import Path

import numpy as np

from tools.c2_confirm_eval import detections, frozen
from tools.c2_n123 import FAM, F, RUNS, holm, load, pvals
from tools.c2_n5_report import FAMS, View
from tools.c2_phase2 import tpr_of

N, K, OUT = 50000, 10, Path("c2/phase9")
NEW, rng = ("cupid", "rosids", "lspr6"), np.random.default_rng(20261227)
within = json.loads((OUT / "within.json").read_text())
t, L = {}, {}
for T in RUNS:
    fam = "nf" if T in FAMS["nf"][1] else "ext"
    x = [load(T, s) for s in range(3)]
    t[T] = np.array([100 * tpr_of(a["t"]) for a in x])
    L[T] = {"blocks": [a["loso"] for a in x], "whole": [View(f"{fam}_s{s}", fam).loso(T)[0] for s in range(3)]}
for T in NEW:
    t[T] = detections(T)
    L[T] = {h: [frozen(h, s) for s in range(3)] for h in ("blocks", "whole")}
res = {}
for how in ("whole", "blocks"):
    for group in (tuple(RUNS), NEW):
        P, Q = {}, {}
        for T in group:
            top = [np.argsort(-L[T][how][s], kind="stable")[:K] for s in range(3)]
            real = float(np.mean([t[T][s][top[s]].mean() for s in range(3)]))
            m = t[T].mean(0)  # the same random set is used in the three seeds: seeds are not independent
            null = m[rng.random((N, 200)).argpartition(K, axis=1)[:, :K]].mean(1)
            mix = np.zeros(N)
            for f in F:  # one random order per family, shared by the three seeds
                i = np.flatnonzero(FAM == f)
                o = i[rng.random((N, len(i))).argsort(1)[:, :K]]
                for s in range(3):
                    mix += t[T][s][o[:, :int((FAM[top[s]] == f).sum())]].sum(1) / (3 * K)
            P[T], Q[T] = pvals(real, m, null), pvals(real, m, mix)
            cross = float(np.mean([t[T][b][t[T][a].argmax()] for a in range(3) for b in range(3) if a != b]))
            res[f"{T}/{how}"] = {"loso": real, "mean": float(m.mean()), "null95": np.percentile(null, [2.5, 97.5]).tolist(), "p": P[T], "p_mix": Q[T], "best": float(t[T].max(1).mean()),
                                 "best_cross": cross, "within": float(np.mean(within[T])), "select_gap": cross - real, "transfer_gap": float(np.mean(within[T])) - cross}
        for T in group:
            res[f"{T}/{how}"]["holm"], res[f"{T}/{how}"]["holm_mix"] = holm(P)[T], holm(Q)[T]
md = ["# Seed-pooled test and gaps (post hoc)", "", "Detection (%), mean of three seeds. Best: chosen in one seed, scored in the others. Holm within the six older and the three new networks.", "",
      "| network | scoring | LOSO top-10 | mean of 200 [95% of random tens] | Holm p | Holm p, same mix | best, same seed | best, other seeds | own network | gap: selection | gap: transfer |", "|" + "---|" * 11]
for k, r in res.items():
    T, how = k.split("/")
    md.append(f"| {T} | {how} | {r['loso']:.1f} | {r['mean']:.1f} [{r['null95'][0]:.1f}, {r['null95'][1]:.1f}] | {r['holm']:.4f} | {r['holm_mix']:.4f} | {r['best']:.1f} | {r['best_cross']:.1f} | {r['within']:.1f} | {r['select_gap']:.1f} | {r['transfer_gap']:.1f} |")
(OUT / "gap.md").write_text("\n".join(md) + "\n", encoding="utf-8")
(OUT / "gap.json").write_text(json.dumps(res, indent=1))
print("\n".join(md))
