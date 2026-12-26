"""Post hoc: does changing the evaluation change rho by more than configuration sampling explains?

Paired bootstrap over hyperparameter clusters (as in c2_n123): rho(choice) - rho(block scoring), three seeds.
    python -m tools.c2_choice_paired   -> c2/phase8/choice_paired.json
"""
import json

import numpy as np
from scipy.stats import rankdata

from tools.c2_n123 import CNT, EQ, FAM, F, ONE, OUT, RUNS, load, wrho
from tools.c2_n5_report import FAMS, View

C, res = CNT[:1000], {}


def boot(x, y, eq=False):
    d = []
    for c in C:
        w = c.copy()
        if eq:
            for f in F:
                m = FAM == f
                w[m] /= w[m].sum()
        k = w > 0
        d.append(wrho(x[k], y[k], w[k]))
    return np.array(d)


print("| target | choice | rho - rho(blocks), seeds 0/1/2 [95% CI] | changed in all seeds |\n|---|---|---|---|")
for T in RUNS:
    fam = "nf" if T in FAMS["nf"][1] else "ext"
    rows = {}
    for s in range(3):
        x, v = load(T, s), View(f"{fam}_s{s}", fam)
        t, L, n = x["t"], x["loso"], x["net"]
        z = (n - n.mean(0)) / np.where(n.std(0) > 0, n.std(0), 1)
        w = np.round(np.array(list(v.loso(T)[1].values())).T, 9)  # whole-network score per source
        wz = (w - w.mean(0)) / np.where(w.std(0) > 0, w.std(0), 1)
        base = (wrho(L, t, ONE), boot(L, t))
        for k, a, e in (("whole network", v.loso(T)[0], False), ("rank mean", np.mean([rankdata(c) for c in n.T], 0), False), ("z mean", z.mean(1), False), ("equal families", L, True),
                        ("rank mean, whole", np.mean([rankdata(c) for c in w.T], 0), False), ("z mean, whole", wz.mean(1), False)):
            p, b = wrho(a, t, EQ if e else ONE) - base[0], boot(a, t, e) - base[1]
            rows.setdefault(k, []).append([float(p), *map(float, np.nanpercentile(b, [2.5, 97.5]))])
    for k, r in rows.items():
        ch = all(q[1] > 0 for q in r) or all(q[2] < 0 for q in r)
        res.setdefault(T, {})[k] = {"diff": r, "changed": ch}
        print(f"| {T} | {k} | " + " / ".join(f"{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]" for q in r) + f" | {'**yes**' if ch else 'no'} |")
print("\nchanged choices per target (of 6):", {T: sum(q["changed"] for q in d.values()) for T, d in res.items()})
(OUT / "choice_paired.json").write_text(json.dumps(res, indent=1))
