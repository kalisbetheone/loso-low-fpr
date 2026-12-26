"""E6 report: applies the writing rules of the analysis plan. Refuses to run on incomplete grids.

    python -m tools.c2_e6_report   (sets LONO_EXP itself)  -> c2/phase6/report.md, results.json
"""

from __future__ import annotations

import os

os.environ["LONO_EXP"] = "configs/external.yaml"

import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from lono.common import load_exp  # noqa: E402
from tools.c2_check import FAMILIES, configs  # noqa: E402
from tools.c2_e_report import KS, e4_one, f3, random_ref, regret  # noqa: E402
from tools.c2_e_run import grid  # noqa: E402
from tools.c2_phase2 import load_rows, tpr_of  # noqa: E402
from tools.c2_rules_seeds import rules  # noqa: E402

P6 = Path("c2/phase6")
MAIN = ["p2_s0", "p2_s1", "p2_s2"]


def capacity(nets):
    cfgs = grid("capacity")
    P = [P6 / f"cap_p2_s{s}" / "raw.jsonl" for s in range(3)]
    if not all(p.exists() and len(load_rows(p)) == len(cfgs) * 10 for p in P):
        return None
    RR, out = [load_rows(p) for p in P], {}
    sp = lambda x: float(stats.spearmanr(np.arange(6), x).correlation) if np.ptp(x) > 0 else 0.0  # noqa: E731
    for T in nets:
        S = [n for n in nets if n != T]
        out[T] = {}
        for f in ("rf", "et", "lgbm"):
            A = np.array([[[100 * tpr_of(np.nanmean(np.concatenate([R[(c["id"], tuple(sorted(x for x in S if x != v)))]["res"][f"loso:{v}"] for v in S]))),
                            100 * tpr_of(R[(c["id"], tuple(sorted(S)))]["res"][f"target:{T}"])] for c in cfgs if c["family"] == f] for R in RR])
            M = A.mean(0)
            a, b = [sp(A[s, :, 0]) for s in range(3)], [sp(A[s, :, 1]) for s in range(3)]
            out[T][f] = {"loso": M[:, 0].tolist(), "target": M[:, 1].tolist(), "rho_loso": sp(M[:, 0]), "rho_target": sp(M[:, 1]),
                         "supported": bool(sp(M[:, 0]) >= .6 and sp(M[:, 1]) <= -.6 and min(a) > 0 and max(b) < 0)}
    return out


def main():
    cfgs, nets = configs(), list(load_exp()["networks"])
    have = {r: P6 / r / "raw.jsonl" for r in MAIN + ["orig_s0"] if (P6 / r / "raw.jsonl").exists() and len(load_rows(P6 / r / "raw.jsonl")) == 2000}
    miss = [r for r in MAIN if r not in have]
    if miss:
        raise SystemExit(f"incomplete: {miss}")
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(e4_one, [(r, p, T) for T in nets for r, p in have.items()]))
    rep, L = {T: {n: d for n, t, d in res if t == T} for T in nets}, ["# E6: four external networks", "",
        "| target | data | rho pAUC1 | Kendall | rho AUC | Delta | spread | floor | top-10 / mean / best (%) | pooled rho |", "|" + "---|" * 10]
    for T in nets:
        for n, v in rep[T].items():
            L.append(f"| {T} | {n} | {f3(v['rho'])} | {f3(v['kendall'])} | {f3(v['rho_auc'])} | {f3(v['delta'])} | {v['spread']:.3f} | {v['floor']:.0%} | "
                     f"{v['top10']:.1f} / {v['mean']:.1f} / {v['best']:.1f} | {f3(v['pooled'])} |")
    V = {}
    for T in nets:
        m = [rep[T][r] for r in MAIN]
        V[T] = ("inconclusive (spread)" if not all(x["ok"] for x in m) else "INVERTED" if all(x["rho"][2] < 0 for x in m)
                else "POSITIVE" if all(x["rho"][1] > 0 for x in m) else "unstable")
    inv, pos = [T for T in nets if V[T] == "INVERTED"], [T for T in nets if V[T] == "POSITIVE"]
    op = [T for T in nets if not V[T].startswith("inconclusive") and all(rep[T][r]["delta"][1] > 0 for r in MAIN)]
    verdict = {"targets": V, "replication": "REPLICATED" if len(inv) >= 2 else "PARTIAL" if inv else "NOT REPLICATED",
               "counterexample": len(pos) >= 2 and not inv, "sign_depends_on_network": bool(inv and pos),
               "operating_point": {"targets": op, "replicated": len(op) >= 2}}
    L += ["", "**" + json.dumps(verdict) + "**", "", "Within-family rho", "", "| target | data | " + " | ".join(FAMILIES) + " |", "|" + "---|" * 7]
    for T in nets:
        for n, v in rep[T].items():
            L.append(f"| {T} | {n} | " + " | ".join(f3(v["family"][f]) for f in FAMILIES) + " |")
    L += ["", "Regret (points of mean TPR over FPR [0,1%])", "", "| target | data | rule | " + " | ".join(f"top-{k}" for k in KS) + " |", "|" + "---|" * 8]
    R = {}
    for T in nets:
        w = {}
        for n, p in have.items():
            r = rules(load_rows(p), cfgs, nets, T)
            t = r.pop("target")
            q, rr = {k: regret(x, t) for k, x in r.items()}, random_ref(t)
            R.setdefault(T, {})[n] = {"random": rr, "rules": q}
            w[n] = all(q["loso_pauc"][k]["regret"] > rr["regret"] for k in (1, 10))
            L.append(f"| {T} | {n} | random | " + " | ".join([f"{rr['regret']:.1f}"] * 5) + " |")
            L += [f"| {T} | {n} | {k} | " + " | ".join(f"{x[j]['regret']:.1f}" for j in KS) + " |" for k, x in q.items()]
        c = sum(w[r] for r in MAIN)
        R[T]["verdict"] = "WORSE than random" if c == 3 else "NOT BETTER than random" if c == 2 else "no claim"
    L += ["", "Regret verdicts: " + json.dumps({T: R[T]["verdict"] for T in nets}), ""]
    cap = capacity(nets)
    if cap:
        L += ["Capacity (P2, three seeds): LOSO / target by level", ""]
        for T in nets:
            for f, d in cap[T].items():
                L.append(f"- {T} {f}: LOSO {np.round(d['loso'], 1).tolist()} (rho {d['rho_loso']:+.2f}); target {np.round(d['target'], 1).tolist()} "
                         f"(rho {d['rho_target']:+.2f}); supported: {d['supported']}")
    (P6 / "results.json").write_text(json.dumps({"rho": rep, "verdict": verdict, "regret": R, "capacity": cap}, indent=1))
    (P6 / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
