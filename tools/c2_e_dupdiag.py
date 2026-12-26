"""Exploratory (not in the analysis plan): which side of the de-duplication changes the ToN-IoT / UNSW-NB15 result.

    python -m tools.c2_e_dupdiag   -> c2/phase5/dupdiag.json
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tools.c2_check as C
from tools.c2_check import spearman_ci
from tools.c2_e_run import MASKS
from tools.c2_e_stored import OUT, TGT, load
from tools.c2_phase2 import fast_pauc, tpr_of


def one(T):
    m = np.load(TGT / f"_meta_{T}.npz")
    y, a = m["y"].astype(int), m["a"].astype(int)
    k = np.load(MASKS / f"{T}.npz")
    ids = k["test"][m["rows"]]
    names = load(T, "test")[3]
    z = np.load(OUT / "stored.npz")
    first = np.zeros(len(y), bool)
    first[np.unique(ids * 2 + y, return_index=True)[1]] = True
    V = {"all rows": np.ones(len(y), bool), "unique benign, all attacks": first | (y == 1),
         "all benign, unique attacks": first | (y == 0), "unique both": first,
         "all rows, no vector with both labels": ~k["both"][ids]}
    cfgs = C.configs()
    P = {v: np.zeros(len(cfgs)) for v in V}
    top = {}
    order = np.argsort(-z[f"{T}/t_orig"])[:5]
    for i, c in enumerate(cfgs):
        s = np.load(TGT / f"{c['id']}_{T}.npy").astype(np.float64)
        for v, q in V.items():
            P[v][i] = fast_pauc(y[q], s[q])
        if i in order:
            thr = np.quantile(s[y == 0], 0.99, method="higher")
            hit = (s > thr) & (y == 1)
            u, n = np.unique(ids[hit], return_counts=True)
            top[c["id"]] = {"tpr": 100 * float(tpr_of(P["all rows"][i])), "tpr_unique": 100 * float(tpr_of(P["unique both"][i])),
                            "hits": int(hit.sum()), "distinct_vectors": int(len(u)), "top3_vector_share": float(np.sort(n)[::-1][:3].sum() / max(1, hit.sum())),
                            "classes": {names[j]: int(x) for j, x in enumerate(np.bincount(a[hit], minlength=len(names))) if x}}
    so, sd = z[f"{T}/s_orig"], z[f"{T}/s_P2"]
    res = {v: {"rho_src_all": spearman_ci(so, p)[:3], "rho_src_unique": spearman_ci(sd, p)[:3],
               "spread": float(np.quantile(p, .9) - np.quantile(p, .1)), "best": 100 * float(tpr_of(p.max())), "mean": 100 * float(tpr_of(p.mean()))} for v, p in P.items()}
    return T, res, top


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(2) as ex:
        for T, r, t in ex.map(one, ["unsw", "ton"]):
            out[T] = {"variants": r, "top5": t}
            print("==", T)
            for v, d in r.items():
                print(f"{v:40s} src all {np.round(d['rho_src_all'], 2)} src unique {np.round(d['rho_src_unique'], 2)} spread {d['spread']:.3f} mean {d['mean']:.1f} best {d['best']:.1f}")
            for c, d in t.items():
                print(c, d)
    Path(OUT / "dupdiag.json").write_text(json.dumps(out, indent=1))
