"""C2 stage 3b (post hoc): source-based selection rules under the three seeds.
Unlabelled-target rules need stored target scores, which the seed runs did not keep.

    python -m tools.c2_rules_seeds
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lono.common import load_exp
from tools.c2_check import configs, spearman_ci
from tools.c2_phase2 import load_rows, tpr_of

RUNS = {"0": "c2/phase2/raw.jsonl", "1": "c2/phase3/b4s1/raw.jsonl", "2": "c2/phase3/b4s2/raw.jsonl"}


def rules(R, cfgs, nets, T):
    S = [n for n in nets if n != T]
    out = {k: [] for k in ["loso_pauc", "loso_worst", "loso_auc", "pooled_pauc", "pooled_auc", "target"]}
    for c in cfgs:
        u, ua, per = [], [], []
        for v in S:
            r = R[(c["id"], tuple(sorted(x for x in S if x != v)))]["res"]
            u += r[f"loso:{v}"]
            ua += r[f"loso_auc:{v}"]
            per.append(float(np.nanmean(r[f"loso:{v}"])))
        f = R[(c["id"], tuple(sorted(S)))]["res"]
        out["loso_pauc"].append(np.nanmean(u)); out["loso_auc"].append(np.nanmean(ua)); out["loso_worst"].append(min(per))
        out["pooled_pauc"].append(f["iid"]); out["pooled_auc"].append(f["iid_auc"]); out["target"].append(f[f"target:{T}"])
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def main():
    nets, cfgs = list(load_exp()["networks"]), configs()
    rep, L = {}, ["# Source selection rules under three seeds (post hoc)", "",
                  "Cells: rho(rule, target pAUC@1%) / top-1 TPR / top-10 TPR / P(top-1 beats random)", ""]
    for T in ["unsw", "ton"]:
        L += [f"## {T}", "", "| rule | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|"]
        per = {}
        for s, p in RUNS.items():
            per[s] = rules(load_rows(p), cfgs, nets, T)
        rep[T] = {}
        for rn in ["loso_pauc", "loso_worst", "loso_auc", "pooled_pauc", "pooled_auc"]:
            cells = []
            for s in RUNS:
                x, t = per[s][rn], per[s]["target"]
                rho = spearman_ci(x, t)[0]
                o = np.argsort(-x, kind="stable")
                best = np.flatnonzero(x == x.max())
                v1 = float(np.mean(t[best]))
                pr = float(np.mean((t < v1) + 0.5 * (t == v1)))
                d = {"rho": rho, "top1": float(tpr_of(v1)), "top10": float(tpr_of(np.mean(t[o[:10]]))), "p": pr,
                     "mean": float(tpr_of(np.mean(t))), "best": float(tpr_of(t.max()))}
                rep[T].setdefault(rn, {})[s] = d
                cells.append(f"{rho:+.2f} / {100 * d['top1']:.1f}% / {100 * d['top10']:.1f}% / {pr:.2f}")
            L.append(f"| {rn} | " + " | ".join(cells) + " |")
        L.append("| all 200 mean / best | " + " | ".join(
            f"{100 * rep[T]['loso_pauc'][s]['mean']:.1f}% / {100 * rep[T]['loso_pauc'][s]['best']:.1f}%" for s in RUNS) + " |")
        L.append("")
    Path("c2/phase3/rules_seeds.json").write_text(json.dumps(rep, indent=1))
    Path("c2/phase3/rules_seeds.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
