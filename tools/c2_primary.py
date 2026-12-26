"""Post hoc, definition committed before the run: one main comparison per target, with effect sizes, intervals and other rules.

Chosen after the results of c2_pool were known, because one estimate per target is easier to judge than twelve tests. Main comparison = the
primary scoring of the check on the new networks: whole-network scores, mean of the raw scores over sources, ten best in each seed, detection
averaged over ten configurations and three seeds. The other eleven averages of c2_pool are the sensitivity analysis.
Reported for all nine targets, whatever the outcome:
- detection of the ten best and of the first choice; mean of the 200 (random choice); mean of the five family means (random choice when every
  family is equally likely), with the 95% range of random sets of two configurations from each family, and a two-sided p against these sets
  (200,000 sets shared by the seeds, Holm within the six older and the three new targets);
- advantage of LOSO's ten best over both means, in points, with a 95% bootstrap interval: hyperparameter settings are drawn again within families
  (c2_n123.CNT, 2,000 resamples), LOSO scores stay fixed, the ten best are taken again. Rough for a top-ten rule, so called approximate;
- the same detection and advantage for two other rules that need only labelled sources: worst source (rank by the lowest whole-network score of any
  held-out source; all nine targets) and pooled validation (train on all sources, score their pooled dev_eval; the six older targets, where it was stored).
Corrected after the first run: a rule that gives all 200 configurations the same score has no ten best and is reported as "no ranking" (worst source
on CIC-IDS2017: no configuration detects anything on HIKARI-2021 when trained on InSDN and USB-IDS-1). The first run had taken the first ten of the list.
Added after the first run (descriptive): the share of each held-out source in the variance of the LOSO score, cov(source, sum) / var(sum), for both scorings.
    LONO_EXP=configs/confirm.yaml python -m tools.c2_primary   -> c2/phase9/primary.{json,md}
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.c2_n123 import CNT, FAM, F, IDS, RUNS, holm, load
from tools.c2_n5_report import FAMS, View
from tools.c2_phase2 import load_rows

OUT, NEW, O, N = Path("c2/phase9"), ("cupid", "rosids", "lspr6"), np.arange(200), 200_000
IX = [np.flatnonzero(FAM == f) for f in F]


def rules(T):
    """Scores of every rule, configurations in the order of IDS, for three seeds."""
    fam, r = "nf" if T in FAMS["nf"][1] else "ext", {"loso": [], "worst": [], "pooled": []}
    for s in range(3):
        v = View(f"{fam}_s{s}", fam)
        S = [n for n in v.nets if n != T]
        U = np.round(np.array([v.score([m for m in S if m != n], n, "dev") for n in S]), 9)
        r["loso"].append(np.round(U.mean(0), 9))
        r["worst"].append(U.min(0))
        if T not in NEW:
            R = load_rows(Path(f"{RUNS[T][0]}/p2_s{s}/raw.jsonl"))
            r["pooled"].append(np.array([R[(i, tuple(sorted(S)))]["res"]["iid"] for i in IDS], float))
    return {k: np.array(x) for k, x in r.items() if x}


def share(T):
    """Per seed: share of the variance of the summed score that comes with each held-out source (the six older targets)."""
    fam, out = "nf" if T in FAMS["nf"][1] else "ext", {"sources": load(T, 0)["S"], "blocks": [], "whole": []}
    for s in range(3):
        for k, U in (("blocks", np.nansum(load(T, s)["u"], 2).T), ("whole", np.array(list(View(f"{fam}_s{s}", fam).loso(T)[1].values())))):
            c = np.array([np.cov(u, U.sum(0))[0, 1] for u in U])
            out[k].append((c / c.sum()).tolist())
    return out


def top(L, t, c, k=10):
    i = np.repeat(O, c.astype(int))
    return float(np.mean([t[s][i[np.argsort(-L[s][i], kind="stable")[:k]]].mean() for s in range(3)]))


def means(t, c):
    m = t.mean(0)
    return float(np.average(m, weights=c)), float(np.mean([np.average(m[i], weights=c[i]) for i in IX]))


def one(T):
    with np.load(OUT / "pool_input.npz") as z:
        t, stored = z[f"t/{T}"], z[f"L/{T}/whole"]
    L, one_ = rules(T), np.ones(200)
    same = all(np.array_equal(np.argsort(-L["loso"][s], kind="stable")[:10], np.argsort(-stored[s], kind="stable")[:10]) for s in range(3))
    a, e = means(t, one_)
    rng, m = np.random.default_rng(20261232), t.mean(0)
    null = sum(m[i[rng.random((N, len(i))).argpartition(2, axis=1)[:, :2]]].sum(1) for i in IX) / 10
    res = {"same_ten_as_stored": same, "mean": a, "equal": e, "equal95": np.percentile(null, [2.5, 97.5]).tolist(), "rules": {}}
    for n, l in L.items():
        if any(len(np.unique(x)) == 1 for x in l):
            res["rules"][n] = {"no_ranking": True}
            continue
        d, b = top(l, t, one_), np.array([[top(l, t, c) - q for q in means(t, c)] for c in CNT])
        res["rules"][n] = {"ten": d, "first": top(l, t, one_, 1), "p_equal": float(min(1, 2 * min((null <= d + 1e-9).mean(), (null >= d - 1e-9).mean()))),
                           "adv": d - a, "adv_ci": np.percentile(b[:, 0], [2.5, 97.5]).tolist(), "adv_equal": d - e, "adv_equal_ci": np.percentile(b[:, 1], [2.5, 97.5]).tolist(),
                           "families": [[int((FAM[np.argsort(-l[s], kind="stable")[:10]] == f).sum()) for f in F] for s in range(3)]}
    if T not in NEW:
        res["share"] = share(T)
    return res


if __name__ == "__main__":
    T9 = ("cic17", "insdn", "usb", "hikari", "unsw", "ton", *NEW)
    with ProcessPoolExecutor(5) as ex:
        res = dict(zip(T9, ex.map(one, T9)))
    for n in ("loso", "worst", "pooled"):
        for g in (T9[:6], NEW):
            p = {T: res[T]["rules"][n]["p_equal"] for T in g if "p_equal" in res[T]["rules"].get(n, {})}
            for T, h in holm(p).items():
                res[T]["rules"][n]["holm_equal"] = h
    (OUT / "primary.json").write_text(json.dumps(res, indent=1))
    md = ["# Main comparison (post hoc)", "", "| target | rule | ten best | first | mean of 200 | equal families [95%] | advantage [95% CI] | against equal families [95% CI] | Holm p, equal families | families of the ten, seeds 0/1/2 |", "|" + "---|" * 10]
    for T, r in res.items():
        assert r["same_ten_as_stored"], T
        for n, q in r["rules"].items():
            if "no_ranking" in q:
                md.append(f"| {T} | {n} | no ranking: all 200 scores are equal |" + " |" * 7)
                continue
            i = lambda k: f"{q[k]:+.1f} [{q[k + '_ci'][0]:+.1f}, {q[k + '_ci'][1]:+.1f}]"  # noqa: B023, E731
            md.append(f"| {T} | {n} | {q['ten']:.1f} | {q['first']:.1f} | {r['mean']:.1f} | {r['equal']:.1f} [{r['equal95'][0]:.1f}, {r['equal95'][1]:.1f}] | {i('adv')} | {i('adv_equal')} | {q['holm_equal']:.4f} | {q['families']} |")
    md += ["", "Largest share of one source in the variance of the LOSO score, seeds 0/1/2:", ""]
    for T, r in res.items():
        if "share" in r:
            md.append(f"- {T}: " + "; ".join(f"{k} " + " / ".join(f"{max(x):.2f} ({r['share']['sources'][int(np.argmax(x))]})" for x in r["share"][k]) for k in ("blocks", "whole")))
    (OUT / "primary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
