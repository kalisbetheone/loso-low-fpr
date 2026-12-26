"""LONO_EXP=configs/confirm.yaml python -m tools.c2_family  -> c2/phase9/family.{md,json}"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tools.c2_confirm_eval import detections, frozen
from tools.c2_n123 import FAM, F, RUNS, load
from tools.c2_n5_report import FAMS, View
from tools.c2_phase2 import tpr_of

OUT, NEW, rng, B = Path("c2/phase9"), ("cupid", "rosids", "lspr6"), np.random.default_rng(20261228), 2000
IX = [np.flatnonzero(FAM == f) for f in F]


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def inside(a, b):
    """Rank correlation after removing family means of the ranks: what LOSO says within a family."""
    a, b = rankdata(a), rankdata(b)
    for i in IX:
        a[i] -= a[i].mean()
        b[i] -= b[i].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


res = {}
for T in (*RUNS, *NEW):
    fam, new = "nf" if T in FAMS["nf"][1] else "ext", detections(T) if T in NEW else None
    for s in range(3):
        if T in NEW:
            t, L = new[s], {h: frozen(h, s) for h in ("whole", "blocks")}
        else:
            x = load(T, s)
            t, L = 100 * tpr_of(x["t"]), {"blocks": x["loso"], "whole": View(f"{fam}_s{s}", fam).loso(T)[0]}
        null = t[rng.random((20000, 200)).argpartition(10, axis=1)[:, :10]].mean(1)
        lim = {q: np.percentile(null, q).tolist() for q in (0.417, 2.5, 97.5, 99.583)}
        for h, l in L.items():
            bs = [np.concatenate([rng.choice(i, len(i)) for i in IX]) for _ in range(B)]
            w = [inside(l[k], t[k]) for k in bs[:500]]
            top = np.argsort(-l, kind="stable")[:10]
            res[f"{T}/{h}/{s}"] = {"rho": rho(l, t), "strat_ci": np.nanpercentile([rho(l[k], t[k]) for k in bs], [2.5, 97.5]).tolist(), "within": inside(l, t),
                                   "within_ci": np.percentile(w, [2.5, 97.5]).tolist(), "families": {f: [float(l[i].mean()), float(t[i].mean()), rho(l[i], t[i])] for f, i in zip(F, IX)},
                                   "top10": {f: int((FAM[top] == f).sum()) for f in F}, "limits": lim}
(OUT / "family.json").write_text(json.dumps(res, indent=1))
md = ["# Families and sensitivity (post hoc)", "", "Per seed 0 / 1 / 2. rho within = rank correlation after removing family means. Limits: a top-10 mean outside them differs from random tens at two-sided 5% (Holm first step for six networks in brackets).", "",
      "| network | scoring | rho | rho within families | LOSO's best family | best family on the target | top-10 families (seed 0) | detectable below / above, seed 0 |", "|" + "---|" * 8]
for T in (*RUNS, *NEW):
    for h in ("whole", "blocks"):
        r = [res[f"{T}/{h}/{s}"] for s in range(3)]
        b = lambda j: " / ".join(max(F, key=lambda f: q["families"][f][j]) for q in r)  # noqa: E731, B023
        m = r[0]["limits"]
        md.append(f"| {T} | {h} | " + " / ".join(f"{q['rho']:+.2f}" for q in r) + " | " + " / ".join(f"{q['within']:+.2f} [{q['within_ci'][0]:+.2f}, {q['within_ci'][1]:+.2f}]" for q in r) +
                  f" | {b(0)} | {b(1)} | {', '.join(f'{f} {n}' for f, n in r[0]['top10'].items() if n)} | {m[2.5]:.1f} / {m[97.5]:.1f} [{m[0.417]:.1f} / {m[99.583]:.1f}] |")
(OUT / "family.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
