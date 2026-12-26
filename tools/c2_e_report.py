"""Stage 5 report: applies the writing rules of the analysis plan to E1, E3 and E4 (runs that are complete).

    python -m tools.c2_e_report   -> c2/phase5/report.md, results.json
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from lono.common import load_exp
from tools.c2_check import FAMILIES, configs, spearman_ci
from tools.c2_phase2 import delta_ci, load_rows, tpr_of
from tools.c2_rules_seeds import RUNS, rules

P5 = Path("c2/phase5")
TARGETS = ["unsw", "ton"]
E4 = {"P2 s0": "p2_s0", "P2 s1": "p2_s1", "P2 s2": "p2_s2", "P2c s0": "p2c_s0", "P3 s0": "p3_s0"}
KS = [1, 5, 10, 20, 50]
FLOOR = 0.4975


def kendall_ci(x, y, B=1000):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rng = np.random.default_rng(0)
    b = [stats.kendalltau(x[i], y[i]).correlation for i in (rng.integers(0, len(x), len(x)) for _ in range(B))]
    return [float(stats.kendalltau(x, y).correlation), float(np.nanquantile(b, .025)), float(np.nanquantile(b, .975))]


def corr(x, t):
    r = [float(v) for v in spearman_ci(x, t)[:3]]
    spread = float(np.nanquantile(t, .9) - np.nanquantile(t, .1))
    return {"rho": r, "spread": spread, "ok": spread >= 0.01, "neg": bool(r[2] < 0)}


def e4_one(args):
    name, path, T = args
    R = load_rows(path)
    cfgs, nets = configs(), list(load_exp()["networks"])
    r = rules(R, cfgs, nets, T)
    S = tuple(sorted(n for n in nets if n != T))
    ta = np.array([R[(c["id"], S)]["res"][f"target_auc:{T}"] for c in cfgs])
    fam = np.array([c["family"] for c in cfgs])
    x, t = r["loso_pauc"], r["target"]
    o = np.argsort(-x, kind="stable")
    d = corr(x, t)
    d.update(kendall=kendall_ci(x, t), rho_auc=[float(v) for v in spearman_ci(r["loso_auc"], ta)[:3]],
             delta=[float(v) for v in delta_ci(r["loso_auc"], ta, x, t)], floor=float(np.mean(t < FLOOR + 1e-4)),
             top10=100 * float(tpr_of(np.mean(t[o[:10]]))), mean=100 * float(tpr_of(np.mean(t))),
             best=100 * float(tpr_of(t.max())), pooled=[float(v) for v in spearman_ci(r["pooled_pauc"], t)[:3]],
             family={f: [float(v) for v in spearman_ci(x[fam == f], t[fam == f])[:3]] for f in FAMILIES})
    return name, T, d


def regret(x, t):
    """Regret of the top-k by x, in points of mean TPR over FPR [0,1%]; ties at the top are averaged for k = 1."""
    tp = 100 * tpr_of(t)
    o = np.argsort(-x, kind="stable")
    best, mean = tp.max(), tp.mean()
    out = {}
    for k in KS:
        q = tp[x == x.max()] if k == 1 else tp[o[:k]]
        out[k] = {"regret": float(best - q.mean()), "norm": float((best - q.mean()) / (best - mean)),
                  "best_in_k": float(q.max()), "p10": float(np.mean(q >= 10)), "p20": float(np.mean(q >= 20))}
    return out


def random_ref(t):
    tp = 100 * tpr_of(t)
    n = len(tp)
    s = np.sort(tp)[::-1]
    from math import comb
    return {"regret": float(tp.max() - tp.mean()), "best": float(tp.max()), "p10": float(np.mean(tp >= 10)),
            "p20": float(np.mean(tp >= 20)),
            "best_in_k": {k: float(sum(s[i] * comb(n - 1 - i, k - 1) for i in range(n - k + 1)) / comb(n, k)) for k in KS}}


def f3(v):
    return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"


def main():
    cfgs, nets = configs(), list(load_exp()["networks"])
    z = np.load(P5 / "stored.npz")
    info = json.loads((P5 / "stored_info.json").read_text())
    rep, L = {"E1": {}, "E3": {}, "E4": {}}, ["# Stage 5: E1, E3, E4", ""]

    runs = {k: P5 / v / "raw.jsonl" for k, v in E4.items()}
    done = {k: p for k, p in runs.items() if p.exists() and len(load_rows(p)) == 1400}
    jobs = [("orig s" + s, p, T) for s, p in RUNS.items() for T in TARGETS] + [(k, p, T) for k, p in done.items() for T in TARGETS]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(e4_one, jobs))
    L += ["## E4", "", "| target | data | rho pAUC1 | Kendall | rho AUC | Delta | spread | floor | top-10 / mean / best (%) | pooled rho |", "|" + "---|" * 10]
    for T in TARGETS:
        d = rep["E4"][T] = {n: v for n, t, v in res if t == T}
        for n, v in d.items():
            L.append(f"| {T} | {n} | {f3(v['rho'])} | {f3(v['kendall'])} | {f3(v['rho_auc'])} | {f3(v['delta'])} | {v['spread']:.3f} | {v['floor']:.0%} | "
                     f"{v['top10']:.1f} / {v['mean']:.1f} / {v['best']:.1f} | {f3(v['pooled'])} |")
        for p in ("P2", "P2c"):
            c = corr(z[f"{T}/s_{p}"], z[f"{T}/t_{p}"])
            d[f"eval-only {p}"] = c
            L.append(f"| {T} | eval-only {p} | {f3(c['rho'])} | | | | {c['spread']:.3f} | | | |")
        need = ["P2 s0", "P2 s1", "P2 s2", "P2c s0"]
        if all(n in d for n in need):
            if not all(d[n]["ok"] for n in need):
                verdict = "inconclusive in: " + ", ".join(n for n in need if not d[n]["ok"])
            elif all(d[n]["neg"] for n in need):
                verdict = "ROBUST to duplicates"
            elif d["P2 s0"]["rho"][0] >= 0 or sum(d[n]["rho"][2] >= 0 for n in need[:3]) >= 2:
                verdict = "DEPENDS on duplicates"
            else:
                verdict = "WEAKENS without duplicates"
            d["verdict"] = verdict
            d["delta_holds"] = all(d[n]["delta"][1] > 0 for n in need[:3])
            L.append(f"\n**{T}: {verdict}; operating-point reversal holds: {d['delta_holds']}**\n")
            L += ["| target | data | rho pAUC1 | |", "|---|---|---|---|"] if T == TARGETS[0] else []
    L += ["", "Within-family rho", "", "| target | data | " + " | ".join(FAMILIES) + " |", "|---|---|" + "---|" * 5]
    for T in TARGETS:
        for n, v in rep["E4"][T].items():
            if isinstance(v, dict) and "family" in v:
                L.append(f"| {T} | {n} | " + " | ".join(f3(v["family"][f]) for f in FAMILIES) + " |")

    L += ["", "## E3", ""]
    for T in TARGETS:
        so = z[f"{T}/s_orig"]
        g = lambda k: z[f"{T}/{k}"]  # noqa: E731
        d = {"micro": corr(so, g("t_orig")), "macro both sides": corr(g("s_macro"), g("t_macro")),
             "macro target only": corr(so, g("t_macro")), f"without {info[T]['dominant']}": corr(so, g("t_nodom")),
             "matched groups": corr(g("s_matched"), g("t_matched")), "unseen classes": corr(so, g("t_unseen"))}
        for j, (c, n) in enumerate(zip(info[T]["classes"], info[T]["counts"])):
            d[f"class {c} (n={n})"] = corr(so, g("cls")[:, j])
        a, b = d["macro both sides"], d[f"without {info[T]['dominant']}"]
        d["verdict"] = ("inconclusive" if not (a["ok"] and b["ok"]) else "NOT driven by one class" if a["neg"] and b["neg"]
                        else "DEPENDS on class composition")
        rep["E3"][T] = d
        L += [f"### {T}: {d['verdict']}", "", "| evaluation | rho | spread | |", "|---|---|---|---|"]
        L += [f"| {k} | {f3(v['rho'])} | {v['spread']:.3f} | {'' if v['ok'] else 'inconclusive (spread)'} |" for k, v in d.items() if k != "verdict"]
        L.append("")

    L += ["## E1", ""]
    for T in TARGETS:
        d = rep["E1"][T] = {}
        src = {("orig s" + s): p for s, p in RUNS.items()} | {k: p for k, p in done.items() if k.startswith("P2 ")}
        for n, p in src.items():
            r = rules(load_rows(p), cfgs, nets, T)
            t = r.pop("target")
            d[n] = {"random": random_ref(t), "rules": {k: regret(x, t) for k, x in r.items()}}
        for tag in ("orig", "P2"):
            ks = [k for k in d if k.startswith(tag + " ")]
            if len(ks) == 3:
                w = [[d[k]["rules"]["loso_pauc"][q]["regret"] > d[k]["random"]["regret"] for q in (1, 10)] for k in ks]
                d[f"verdict {tag}"] = ("WORSE than random" if all(all(x) for x in w) else
                                       "NOT BETTER than random" if sum(all(x) for x in w) >= 2 else "no claim")
        L += [f"### {T}: orig {d.get('verdict orig')}; P2 {d.get('verdict P2')}", "",
              "| data | rule | " + " | ".join(f"regret top-{k}" for k in KS) + " | best in top-10 | P(>=10%) top-10 |", "|" + "---|" * 9]
        for n, v in d.items():
            if not isinstance(v, dict):
                continue
            rr = v["random"]
            L.append(f"| {n} | random | " + " | ".join([f"{rr['regret']:.1f}"] * 5) + f" | {rr['best_in_k'][10]:.1f} | {rr['p10']:.0%} |")
            for k, q in v["rules"].items():
                L.append(f"| {n} | {k} | " + " | ".join(f"{q[j]['regret']:.1f}" for j in KS) + f" | {q[10]['best_in_k']:.1f} | {q[10]['p10']:.0%} |")
        e, o = 100 * tpr_of(z[f"{T}/t_even"]), 100 * tpr_of(z[f"{T}/t_odd"])
        d["oracle_cf"] = {"naive": float((e.max() + o.max()) / 2), "cross_fitted": float((o[e.argmax()] + e[o.argmax()]) / 2)}
        L += ["", f"Oracle on the same blocks {d['oracle_cf']['naive']:.1f}%, cross-fitted {d['oracle_cf']['cross_fitted']:.1f}%", ""]
    (P5 / "results.json").write_text(json.dumps(rep, indent=1))
    (P5 / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
