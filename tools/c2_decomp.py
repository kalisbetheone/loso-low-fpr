"""Post hoc, definition committed before the run: the main comparison of c2_primary with seeds in the uncertainty, split by model family.

Written after per-seed advantages and the family split of LOSO had been looked at for four targets (without intervals); the rest is new.
For each target and rule of c2_primary (LOSO, worst source, pooled validation), ten best in each seed, whole-network scores:
- advantage over the mean of the 200, in each seed and on average;
- family part = mean, over the ten best, of the mean detection of their family in that seed, minus the mean of the 200;
  member part = advantage - family part, i.e. ten best minus what random members of the same families detect;
- 95% intervals from 2,000 resamples of hyperparameter settings within families (the draws of c2_primary) and, in the same resample, of the three
  seeds with replacement. LOSO scores stay fixed, the ten best are taken again. Three seeds are few, so these intervals are still rough;
- number of configurations that are among the ten best in all three seeds, and Spearman correlation of the rule's ranking between seeds.
For the feature sets of c2_control, target CIC-IDS2017: detection of the ten best itself (mean over the six averages), next to the mean of the 200,
and the change of both against all features in the same seed. No new test and no threshold.
Corrected after the first run: a rule that gives all configurations the same score is reported as "no ranking" (worst source on CIC-IDS2017).
Added after the first run (descriptive): for all rules and feature sets the mean detection of each family, the families picked, and for the feature sets the family part.
    LONO_EXP=configs/confirm.yaml python -m tools.c2_decomp <dir with control*.jsonl>   -> c2/phase9/decomp.{json,md}
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from tools.c2_n123 import CNT, F
from tools.c2_primary import IX, NEW, O, OUT, rules

FI = np.empty(200, int)
for _k, _i in enumerate(IX):
    FI[_i] = _k


def parts(l, t, c):
    """Advantage and family part in one seed; c = how often each configuration is drawn."""
    i = np.repeat(O, c.astype(int))
    q = i[np.argsort(-l[i], kind="stable")[:10]]
    m = np.average(t, weights=c)
    f = np.array([np.average(t[j], weights=c[j]) for j in IX])
    return t[q].mean() - m, f[FI[q]].mean() - m


def one(T):
    with np.load(OUT / "pool_input.npz") as z:
        t = z[f"t/{T}"]
    rng, res = np.random.default_rng(20261241), {}
    draw = rng.integers(0, 3, (len(CNT), 3))
    for n, L in rules(T).items():
        if any(len(np.unique(x)) == 1 for x in L):
            res[n] = {"no_ranking": True}
            continue
        a = np.array([parts(L[s], t[s], np.ones(200)) for s in range(3)])
        b = np.array([[parts(L[s], t[s], c) for s in range(3)] for c in CNT])
        b = np.array([b[k, d].mean(0) for k, d in enumerate(draw)])
        v = {"adv": (a[:, 0], b[:, 0]), "family": (a[:, 1], b[:, 1]), "member": (a[:, 0] - a[:, 1], b[:, 0] - b[:, 1])}
        ten = [set(np.argsort(-L[s], kind="stable")[:10].tolist()) for s in range(3)]
        res[n] = {k: {"seeds": x.tolist(), "mean": float(x.mean()), "ci": np.percentile(y, [2.5, 97.5]).tolist()} for k, (x, y) in v.items()}
        res[n] |= {"picked": np.mean([np.bincount(FI[list(x)], minlength=5) for x in ten], 0).tolist(), "family_means": [float(t[:, i].mean()) for i in IX]}
        res[n] |= {"in_all_seeds": len(set.intersection(*ten)), "in_any_seed": len(set.union(*ten)), "rho_seeds": [float(spearmanr(L[i], L[j])[0]) for i, j in ((0, 1), (0, 2), (1, 2))]}
    return res


def control(src):
    from tools import c2_control as C
    R, old = {C.key(r): r for f in sorted(Path(src).glob("control*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}, C.stored()
    runs = [(k, s, x) for k, w in (("full", "with"), ("length", "without")) for s, x in enumerate(old[w])] + [(*u, C.unit(R, u)) for u in C.UNITS]
    rows = []
    for k, s, (t, L) in runs:
        q = np.mean([parts(l, t, np.ones(200)) for l in L.values()], 0)
        pick = np.mean([np.bincount(FI[np.argsort(-l, kind="stable")[:10]], minlength=5) for l in L.values()], 0)
        rows.append({"set": k, "seed": s, "mean": float(t.mean()), "ten": float(t.mean() + q[0]), "family_part": float(q[1]), "family_means": [float(t[i].mean()) for i in IX], "picked": pick.tolist()})
    for r in rows:
        r["d_mean"], r["d_ten"] = r["mean"] - rows[r["seed"]]["mean"], r["ten"] - rows[r["seed"]]["ten"]
    return rows


if __name__ == "__main__":
    T9 = ("cic17", "insdn", "usb", "hikari", "unsw", "ton", *NEW)
    with ProcessPoolExecutor(5) as ex:
        res = dict(zip(T9, ex.map(one, T9)))
    c = control(sys.argv[1])
    (OUT / "decomp.json").write_text(json.dumps({"targets": res, "control": c}, indent=1))
    f = lambda q: f"{q['mean']:+.1f} [{q['ci'][0]:+.1f}, {q['ci'][1]:+.1f}] ({' / '.join(f'{x:+.1f}' for x in q['seeds'])})"  # noqa: E731
    md = ["# Main comparison with seeds, split by family (post hoc)", "", "| target | rule | advantage [95%] (seeds) | family part | member part | in all / any seed | rho between seeds |", "|" + "---|" * 7]
    md += [f"| {T} | {n} | {f(q['adv'])} | {f(q['family'])} | {f(q['member'])} | {q['in_all_seeds']} / {q['in_any_seed']} | {' / '.join(f'{x:.2f}' for x in q['rho_seeds'])} |" for T, r in res.items() for n, q in r.items() if "adv" in q]
    md += [f"| {T} | {n} | no ranking: all 200 scores are equal |" + " |" * 4 for T, r in res.items() for n, q in r.items() if "no_ranking" in q]
    md += ["", "# Feature sets, CIC-IDS2017", "", f"| set | runs | mean of 200 | ten best | change of the mean | change of the ten best | family part | mean detection of {' / '.join(F)} | picked of ten |", "|" + "---|" * 9]
    for k, g in (("all features", ["full"]), ("without lengths and bytes", ["length"]), ("without inter-arrival times", ["time"]), ("random sets", [f"r{i:02d}" for i in range(21)])):
        x = [r for r in c if r["set"] in g]
        md.append(f"| {k} | {len(x)} | " + " | ".join(f"{np.mean([r[q] for r in x]):.1f} [{min(r[q] for r in x):.1f}, {max(r[q] for r in x):.1f}]" for q in ("mean", "ten", "d_mean", "d_ten", "family_part")) + "".join(" | " + " / ".join(f"{v:.1f}" for v in np.mean([r[q] for r in x], 0)) for q in ("family_means", "picked")) + " |")
    (OUT / "decomp.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
