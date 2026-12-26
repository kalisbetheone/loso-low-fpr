"""Post hoc, definition committed before the run: how much of the main comparison is validation on one source, and what each family detects.

With raw averages one held-out source carries most of the variance of the LOSO score (c2_primary). For all nine targets, whole-network scores, ten best in each seed:
A. the main comparison again with the ranks and with the z-scores of the sources averaged instead of the raw scores (scores of pool_input.npz);
B. selection by the score of each single held-out source, and how many of its ten best are also among the ten best by LOSO (raw average), mean of three seeds.
   Many configurations can have the same score on one source. Those that tie at the tenth place share the remaining places equally (expected value);
   the largest number that ties is reported, and a source that gives all configurations the same score in a seed gives "no ranking".
A and B: advantage over the mean of the 200 configurations and its family part, with 95% intervals from the resamples of c2_decomp (2,000, settings within families
and the three seeds; the scores stay fixed, the ten best are taken again). An interval that excludes zero is called a gain or a loss, as in the main comparison. No other test.
C. Descriptive: mean detection of each model family on each target, mean of three seeds, next to the mean of the 200 and the mean of the five families.
All rows are reported.
    LONO_EXP=configs/confirm.yaml python -m tools.c2_single   -> c2/phase9/single.{json,md}
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tools.c2_audit2 import low_priority
from tools.c2_decomp import FI
from tools.c2_n123 import CNT, F
from tools.c2_n5_report import FAMS, View
from tools.c2_primary import IX, NEW, OUT


def places(l, c, k=10):
    """Share of the k places that each configuration gets; c = how often it is drawn."""
    u, inv = np.unique(-l, return_inverse=True)
    n = np.bincount(inv, weights=c)
    got = np.clip(k - (np.cumsum(n) - n), 0, n)
    return c * (got / np.where(n > 0, n, 1))[inv], int(n[np.flatnonzero(got)[-1]])


def parts(l, t, c):
    w, m = places(l, c)[0] / 10, np.average(t, weights=c)
    f = np.array([np.average(t[j], weights=c[j]) for j in IX])
    return w @ t - m, w @ f[FI] - m


def one(T):
    with np.load(OUT / "pool_input.npz") as z:
        t, L = z[f"t/{T}"], {k: z[f"L/{T}/{k}"] for k in ("whole", "wrank", "wz")}
    fam, U = "nf" if T in FAMS["nf"][1] else "ext", {}
    for s in range(3):
        v = View(f"{fam}_s{s}", fam)
        S = [n for n in v.nets if n != T]
        for n in S:
            U.setdefault(n, []).append(np.round(np.array(v.score([m for m in S if m != n], n, "dev")), 9))
    assert np.allclose(np.mean([np.array(u) for u in U.values()], 0), L["whole"], atol=1e-6), T
    draw, one_ = np.random.default_rng(20261241).integers(0, 3, (len(CNT), 3)), np.ones(200)
    base, res = [places(l, one_)[0] for l in L["whole"]], {}
    for n, l in {**L, **{f"source:{k}": np.array(u) for k, u in U.items()}}.items():
        if any(len(np.unique(x)) == 1 for x in l):
            res[n] = {"no_ranking": True}
            continue
        a = np.array([parts(l[s], t[s], one_) for s in range(3)])
        b = np.array([[parts(l[s], t[s], c) for s in range(3)] for c in CNT])
        b = np.array([b[k, d].mean(0) for k, d in enumerate(draw)])
        w = [places(l[s], one_) for s in range(3)]
        res[n] = {k: {"seeds": a[:, i].tolist(), "mean": float(a[:, i].mean()), "ci": np.percentile(b[:, i], [2.5, 97.5]).tolist()} for i, k in enumerate(("adv", "family"))}
        res[n] |= {"ten": float(np.mean([w[s][0] @ t[s] / 10 for s in range(3)])), "tied": max(x[1] for x in w), "shared": float(np.mean([np.minimum(w[s][0], base[s]).sum() for s in range(3)])),
                   "picked": np.mean([np.bincount(FI, weights=x[0], minlength=5) for x in w], 0).tolist()}
    return {"mean": float(t.mean()), "families": [float(t[:, i].mean()) for i in IX], "best": [float(t[:, i].max(1).mean()) for i in IX], "rules": res}


if __name__ == "__main__":
    T9 = ("cic17", "insdn", "usb", "hikari", "unsw", "ton", *NEW)
    with ProcessPoolExecutor(6, initializer=low_priority) as ex:
        res = dict(zip(T9, ex.map(one, T9)))
    (OUT / "single.json").write_text(json.dumps(res, indent=1))
    f = lambda q: f"{q['mean']:+.1f} [{q['ci'][0]:+.1f}, {q['ci'][1]:+.1f}] ({' / '.join(f'{x:+.1f}' for x in q['seeds'])})"  # noqa: E731
    md = ["# Ten best by the average and by each single source (post hoc)", "", f"| target | ranked by | ten best | advantage [95%] (seeds) | family part | shared with LOSO | tied at place 10 | picked {' / '.join(F)} |", "|" + "---|" * 8]
    for T, r in res.items():
        for n, q in r["rules"].items():
            md.append(f"| {T} | {n} | no ranking |" + " |" * 5 if "no_ranking" in q else f"| {T} | {n} | {q['ten']:.1f} | {f(q['adv'])} | {f(q['family'])} | {q['shared']:.1f} | {q['tied']} | {' / '.join(f'{x:.1f}' for x in q['picked'])} |")
    md += ["", "# Mean detection by family", "", f"| target | mean of 200 | mean of families | {' | '.join(F)} |", "|" + "---|" * 8]
    md += [f"| {T} | {r['mean']:.1f} | {np.mean(r['families']):.1f} | {' | '.join(f'{x:.1f} (best {y:.1f})' for x, y in zip(r['families'], r['best']))} |" for T, r in res.items()]
    (OUT / "single.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
