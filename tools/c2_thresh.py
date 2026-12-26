"""false-positive and true-positive rate on the target when the threshold is set on the sources.

    LONO_EXP=configs/confirm.yaml python -m tools.c2_thresh <dir with part*.jsonl and scores/>   -> c2/phase10/thresh_input.npz, thresh.{json,md}
Without a directory the stored thresh_input.npz is read. Definitions and reading rules were fixed before the run. An alarm is a score above the threshold.
"seen": threshold from dev_eval of the training networks, scored by the final model, without flows whose vector is in the training data (c2_thresh_run).
"held": each source scored by a model that was not trained on it (only LOSO's ten best). "target": threshold set on the target itself, for reference.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.c2_audit2 import low_priority
from tools.c2_n123 import CNT, F
from tools.c2_n5_report import IDS
from tools.c2_phase2 import tpr_of
from tools.c2_primary import IX, rules
from tools.c2_single import places
from tools.c2_thresh_run import ALPHA, EXT, NEW, NF, OLD, P10, jobs, part, rates, threshold

T9, OUT = (*OLD, *NEW), P10 / "thresh_input.npz"


def compute(src):
    """Per target and seed: array (configuration, rule, alpha, [fpr, tpr, fpr and tpr on flows as distributed]) and pooled validation."""
    src = Path(src)
    R = {(r["s"], r["key"], r["cfg"]): r for f in sorted(src.rglob("part*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}
    files = {f.name: f for f in src.rglob("scores/*.npz")}
    with np.load("c2/phase9/pool_input.npz") as z:
        top = {(T, s): [IDS[i] for i in np.argsort(-z[f"L/{T}/whole"][s], kind="stable")[:10]] for T in T9 for s in range(3)}
        pauc = {T: z[f"t/{T}"] for T in T9}
    need = [(j[0], j[1], j[3]["id"]) for j in jobs({f"{'new' if T == 'cupid' else T}|{s}": v for (T, s), v in top.items()})]
    miss = [j for j in need if j not in R]
    if miss:
        raise SystemExit(f"incomplete: {len(miss)} of {len(need)} fits missing, first {miss[:3]}")
    out, load = {}, lambda s, k, c, n: np.load(files[f"{s}_{k}_{c}.npz"])[n]
    for T in T9:
        S, d = [n for n in (NF if T in NF else EXT) if n != T], []
        for s in range(3):
            key, res, pooled = "new" if T in NEW else T, np.full((len(IDS), 3, 2, 4), np.nan), np.zeros((len(IDS), 2))
            _, y, _, n = part(T, "test", s)
            for i, c in enumerate(IDS):
                r = R[s, key, c]
                pooled[i], res[i, 0], res[i, 2] = r["pooled"], r[T]["seen"], r[T]["target"]
                d.append(100 * float(tpr_of(r[T]["pauc"])) - pauc[T][s, i])
                if c in top[T, s]:
                    held, t = [load(s, v if T in NEW else f"held-{T}-{v}", c, f"held/{v}") for v in S], load(s, key, c, T)
                    res[i, 1] = [rates(threshold(held, a), t, y, n) for a in ALPHA]
            out[f"r/{T}/{s}"], out[f"pooled/{T}/{s}"] = res, pooled
        print(T, f"detection against the first run: largest difference {np.abs(d).max():.2f} points, mean of the 200 {np.mean(d):+.3f}", flush=True)
    np.savez_compressed(OUT, **out)


def verdict(m, a):
    return "holds" if (m <= 2 * a).all() else "exceeded" if (m > 2 * a).all() else "not stable"


def summary(T):
    with np.load(OUT) as z:
        R, P = np.array([z[f"r/{T}/{s}"] for s in range(3)]), np.array([z[f"pooled/{T}/{s}"] for s in range(3)])  # seed, configuration, rule, alpha, rate
    with np.load("c2/phase9/pool_input.npz") as z:
        L, det = z[f"L/{T}/whole"], z[f"t/{T}"]
    ten = np.array([np.argsort(-L[s], kind="stable")[:10] for s in range(3)])
    rk = {"loso": L, "worst": rules(T)["worst"], "pooled": np.round(P[:, :, 1], 9)}
    out = {"alpha": {}, "pooled_change": {}}
    draw = np.random.default_rng(20261241).integers(0, 3, (len(CNT), 3))
    for m, a in enumerate(ALPHA):
        r = out["alpha"][str(a)] = {}
        for j, rule in enumerate(("seen", "held", "target")):
            q = np.array([R[s, ten[s], j, m] for s in range(3)])
            r[rule] = {"ten_median_fpr": np.median(q[:, :, 0], 1).tolist(), "ten_mean": q.mean((0, 1)).tolist(), "ten_fpr_range": [float(q[:, :, 0].min()), float(q[:, :, 0].max())],
                       "first": q[:, 0].mean(0).tolist(), "first_fpr": q[:, 0, 0].tolist(), "ten_median_fpr_distributed": np.median(q[:, :, 2], 1).tolist(),
                       "verdict": verdict(np.median(q[:, :, 0], 1), a), "verdict_distributed": verdict(np.median(q[:, :, 2], 1), a)}
        x, use = R[:, :, 0, m], ((R[:, :, 0, m, 0] <= 2 * a) & (R[:, :, 0, m, 1] >= 0.1)).astype(float)
        r["all"] = {"median_fpr": float(np.median(x[:, :, 0])), "mean": x.mean((0, 1)).tolist(), "within": float((x[:, :, 0] <= a).mean()), "above2": float((x[:, :, 0] > 2 * a).mean()),
                    "above10": float((x[:, :, 0] > 10 * a).mean()), "above10_seeds": (x[:, :, 0] > 10 * a).mean(1).tolist(), "usable": float(use.mean()), "usable_target_threshold": float((R[:, :, 2, m, 1] >= 0.1).mean()),
                    "usable_families": {f: float(use[:, i].mean()) for f, i in zip(F, IX)}, "families_median_fpr": {f: float(np.median(x[:, i, 0])) for f, i in zip(F, IX)}}
        r["usable"] = {}
        for k, l in rk.items():
            if any(len(np.unique(v)) == 1 for v in l):
                r["usable"][k] = {"no_ranking": True}
                continue
            g = lambda c: np.array([places(l[s], c)[0] @ use[s] / 10 - np.average(use[s], weights=c) for s in range(3)])  # noqa: B023, E731
            o, b = g(np.ones(200)), np.array([g(c) for c in CNT])
            b = np.array([b[i, d].mean() for i, d in enumerate(draw)])
            r["usable"][k] = {"ten": float(np.mean([places(l[s], np.ones(200))[0] @ use[s] / 10 for s in range(3)])), "difference": float(o.mean()), "seeds": o.tolist(), "ci": np.percentile(b, [2.5, 97.5]).tolist()}
    for k, l in (("raw", P[:, :, 0]), ("clean", P[:, :, 1])):
        l = np.round(l, 9)
        w = [places(l[s], np.ones(200))[0] / 10 for s in range(3)]
        out["pooled_change"][k] = {"ten": float(np.mean([w[s] @ det[s] for s in range(3)])), "advantage": float(np.mean([w[s] @ det[s] - det[s].mean() for s in range(3)]))}
    out["pooled_change"]["largest_score_change"] = float(100 * np.abs(P[:, :, 0] - P[:, :, 1]).max() * 2 * 0.995)
    return T, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?")
    a = ap.parse_args()
    if a.src:
        compute(a.src)
    with ProcessPoolExecutor(5, initializer=low_priority) as ex:
        res = dict(ex.map(summary, T9))
    (P10 / "thresh.json").write_text(json.dumps(res, indent=1))
    p = lambda v: f"{100 * v:.2f}"  # noqa: E731
    md = ["# Thresholds set on the sources"]
    for a in map(str, ALPHA):
        md += ["", f"## alpha = {100 * float(a):g}%", "", "| target | seen: median FPR of the ten, seeds | mean FPR / TPR | verdict (as distributed) | held: median FPR, seeds | mean FPR / TPR | verdict | target threshold: TPR | 200: median FPR | within / >2x / >10x | usable: 200 | LOSO | worst | pooled |", "|" + "---|" * 14]
        for T, r in res.items():
            q = r["alpha"][a]
            s, h, t, l, u = q["seen"], q["held"], q["target"], q["all"], q["usable"]
            f = lambda k: "no ranking" if "no_ranking" in u[k] else f"{p(u[k]['ten'])} ({p(u[k]['difference'])} [{p(u[k]['ci'][0])}, {p(u[k]['ci'][1])}])"  # noqa: B023, E731
            md.append(f"| {T} | {' / '.join(map(p, s['ten_median_fpr']))} | {p(s['ten_mean'][0])} / {p(s['ten_mean'][1])} | {s['verdict']} ({s['verdict_distributed']}) | {' / '.join(map(p, h['ten_median_fpr']))} | {p(h['ten_mean'][0])} / {p(h['ten_mean'][1])} | {h['verdict']} | {p(t['ten_mean'][1])} | {p(l['median_fpr'])} | {p(l['within'])} / {p(l['above2'])} / {p(l['above10'])} | {p(l['usable'])} | {f('loso')} | {f('worst')} | {f('pooled')} |")
    md += ["", "## Pooled validation without the flows shared with the training data: ten best and advantage, before -> after", ""]
    md += [f"- {T}: {r['pooled_change']['raw']['ten']:.1f} ({r['pooled_change']['raw']['advantage']:+.1f}) -> {r['pooled_change']['clean']['ten']:.1f} ({r['pooled_change']['clean']['advantage']:+.1f})" for T, r in res.items()]
    (P10 / "thresh.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
