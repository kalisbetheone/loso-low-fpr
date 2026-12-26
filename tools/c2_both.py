"""Post hoc, definition committed before the run: two checks on the text of Section 4.1 and on vectors that carry both labels.

A. Signs (Section 4.1). For the seven ways to compute rho, the sign rule of the paper is applied to every cell: negative or positive if the 95% interval
   (2,000 resamples of hyperparameter settings within families) excludes zero on the same side in all three seeds. A cell reverses a stable sign if both the
   cell and the first column are stable and the signs differ. For HIKARI-2021: spread of target detection and rho without the MLPs.
B. Vectors with both labels. They stay in the main data condition (one row per vector and label). P2c drops every vector that has both labels anywhere in the network.
   1. Share of the test flows that such vectors make up, and the ceiling: detection of a perfect scorer that knows the share of attacks of every test vector.
   2. Extra trees trained on the target's own dev_fit (as in c2_within): trained and tested on P2, trained on P2 and tested on P2c, both on P2c. Three seeds.
      Reading rule for ToN-IoT, where P2 gives 11.1%: "main reason" if P2c/P2c reaches at least 50%; "contributes" if it gains at least 10 points; else "not the reason".
   3. The 200 source-trained configurations. ROSIDS23, CUPID, LSPR23-IPv6: stored scores, test flows without such vectors, three seeds. UNSW-NB15 and ToN-IoT: the stored
      runs that were retrained on P2c (seed 0, time-block LOSO only). Reported: mean, best, ten best by LOSO, share below 0.5%, whether the network has signal
      (best >= 10%, mean >= 2%). The conclusion "near chance" stands if the network still has no signal.
P2c uses the labels of the test flows, so it is a diagnosis and not a protocol for practice.
    LONO_EXP=configs/confirm.yaml python -m tools.c2_both   -> c2/phase9/both.{json,md}
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier

import tools.c2_check as C
import tools.c2_e_run as E
from lono.common import load_exp
from lono.features import feature_names
from tools.c2_audit2 import low_priority
from tools.c2_n123 import CNT, EQ, FAM, F, IDS, ONE, RUNS, load, wrho
from tools.c2_n5_report import FAMS, View, verdict
from tools.c2_phase2 import fast_pauc, load_rows, tpr_of
from tools.c2_primary import NEW, rules
from tools.c2_rerun import _test_rows_seeded
from tools.c2_within import NETS

OUT = Path("c2/phase9")
det = lambda y, s: 100 * float(tpr_of(fast_pauc(y.astype(int), s)))  # noqa: E731


def rho(x, y, eq=False):
    d = []
    for c in CNT:
        w = c.astype(float).copy()
        if eq:
            for f in F:
                m = FAM == f
                w[m] /= w[m].sum()
        k = w > 0
        d.append(wrho(x[k], y[k], w[k]))
    return [wrho(x, y, EQ if eq else ONE), *map(float, np.nanpercentile(d, [2.5, 97.5]))]


def signs(T):
    fam, rows, extra = "nf" if T in FAMS["nf"][1] else "ext", {}, []
    z = lambda n: (n - n.mean(0)) / np.where(n.std(0) > 0, n.std(0), 1)  # noqa: E731
    rk = lambda n: np.mean([rankdata(c) for c in n.T], 0)  # noqa: E731
    for s in range(3):
        x, v = load(T, s), View(f"{fam}_s{s}", fam)
        t, L, n = x["t"], x["loso"], x["net"]
        w = np.round(np.array(list(v.loso(T)[1].values())).T, 9)
        for k, a, e in (("blocks raw", L, False), ("blocks ranks", rk(n), False), ("blocks z", z(n).mean(1), False), ("whole raw", v.loso(T)[0], False), ("whole ranks", rk(w), False),
                        ("whole z", z(w).mean(1), False), ("blocks, equal families", L, True)):
            rows.setdefault(k, []).append(rho(a, t, e))
        q, m = 100 * tpr_of(t), FAM != "mlp"
        extra.append({"p90_p10_pauc": float(np.subtract(*np.percentile(t, [90, 10]))), "below_chance": float(np.mean(q < .5)), "best": float(q.max()), "mean": float(q.mean()),
                      "best_without_mlp": float(q[m].max()), "rho_without_mlp": wrho(L[m], t[m], ONE[m])})
    lab = {k: verdict(r) for k, r in rows.items()}
    b = lab["blocks raw"]
    return {"rho": rows, "label": lab, "reversed": [k for k, q in lab.items() if {b, q} == {"negative", "positive"}], "target": extra}


def target(a):
    net, conf, ph = a
    cfg, out = load_exp(f"configs/{conf}.yaml"), []
    E.MASKS, n = Path(f"c2/phase{ph}/masks"), len(feature_names(cfg.get("include_ttl", False)))
    both, ids = (lambda z: (z["both"], z["test"]))(np.load(E.MASKS / f"{net}.npz"))
    X, y, t = C._load(cfg, net, "dev_fit", n)
    tr = {p: E.protocol_rows(net, "dev_fit", y, t, p) for p in ("P2", "P2c")}
    for s in range(3):
        base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net)
        Z, yz, tz = C._load(cfg, net, "test", n, base)
        te = {p: E.protocol_rows(net, "test", yz, tz, p, base) for p in ("P2", "P2c")}
        i, w = ids[base[te["P2"]]], yz[te["P2"]].astype(int)
        amb, u = both[i], np.unique(i, return_inverse=True)[1].ravel()
        share = (np.bincount(u, weights=w) / np.bincount(u))[u]
        r = {"train": {p: [int((y[k] == 0).sum()), int((y[k] == 1).sum())] for p, k in tr.items()}, "test": {p: [int((yz[k] == 0).sum()), int((yz[k] == 1).sum())] for p, k in te.items()},
             "both_benign": float(amb[w == 0].mean()), "both_attack": float(amb[w == 1].mean()), "ceiling": det(w, share)}
        m = {p: ExtraTreesClassifier(200, n_jobs=1, random_state=s).fit(X[k], y[k]) for p, k in tr.items()}
        for a_, b_ in (("P2", "P2"), ("P2", "P2c"), ("P2c", "P2c")):
            r[f"{a_}/{b_}"] = det(yz[te[b_]], m[a_].predict_proba(Z[te[b_]])[:, 1])
        if net in NEW:
            q = np.array([np.load(OUT / f"runs/s{s}/{net}/{c}.npy") for c in IDS])
            assert q.shape[1] == len(w)
            r["t200"] = {"P2": [det(w, x) for x in q], "P2c": [det(w[~amb], x[~amb]) for x in q]}
        out.append(r)
    return net, out


def desc(t, L):
    t, o = np.asarray(t), np.argsort(-L, kind="stable")[:10]
    return {"mean": float(t.mean()), "best": float(t.max()), "ten": float(t[o].mean()), "below_chance": float((t < .5).mean()), "signal": bool(t.max() >= 10 and t.mean() >= 2)}


if __name__ == "__main__":
    with ProcessPoolExecutor(6, initializer=low_priority) as ex:
        fa, fb = [ex.submit(signs, T) for T in RUNS], [ex.submit(target, a) for a in NETS]
        A, B = dict(zip(RUNS, [f.result() for f in fa])), dict(f.result() for f in fb)
    P = {}
    for T in NEW:
        L = rules(T)["loso"]
        P[T] = {p: [desc(r["t200"][p], L[s]) for s, r in enumerate(B[T])] for p in ("P2", "P2c")}
        for r in B[T]:
            del r["t200"]
    for T in ("unsw", "ton"):
        S, P[T] = [n for n in RUNS[T][1] if n != T], {}
        for p in ("p2", "p2c"):
            R = load_rows(Path(f"c2/phase5/{p}_s0/raw.jsonl"))
            L = np.nanmean([[x for v in S for x in R[(i, tuple(sorted(n for n in S if n != v)))]["res"][f"loso:{v}"]] for i in IDS], 1)
            t = np.array([R[(i, tuple(sorted(S)))]["res"][f"target:{T}"] for i in IDS])
            P[T][p.upper().replace("C", "c")] = [{**desc(100 * tpr_of(t), L), "rho": rho(L, t)}]
    (OUT / "both.json").write_text(json.dumps({"signs": A, "reference": B, "population": P}, indent=1))
    c3 = lambda r: " / ".join(f"{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]" for q in r)  # noqa: E731
    md = ["# A. Sign of rho in every cell, seeds 0 / 1 / 2", "", "| target | way | rho [95%] | label | reverses |", "|---|---|---|---|---|"]
    md += [f"| {T} | {k} | {c3(r)} | {a['label'][k]} | {'yes' if k in a['reversed'] else ''} |" for T, a in A.items() for k, r in a["rho"].items()]
    md += ["", "| target | p90-p10 of target pAUC | below 0.5% | mean / best detection | best without MLPs | rho without MLPs |", "|---|---|---|---|---|---|"]
    j = lambda x, k, f: " / ".join(format(q[k], f) for q in x)  # noqa: E731
    md += [f"| {T} | {j(a['target'], 'p90_p10_pauc', '.4f')} | {j(a['target'], 'below_chance', '.0%')} | {j(a['target'], 'mean', '.1f')} ; {j(a['target'], 'best', '.1f')} | {j(a['target'], 'best_without_mlp', '.1f')} | {j(a['target'], 'rho_without_mlp', '+.2f')} |" for T, a in A.items()]
    md += ["", "# B. Vectors with both labels: reference model (mean of three seeds)", "", "| network | benign test flows with such vectors | attacks | ceiling on P2 | P2/P2 | P2/P2c | P2c/P2c | test flows P2 -> P2c, seed 0 |", "|" + "---|" * 8]
    m = lambda r, k: np.mean([q[k] for q in r])  # noqa: E731
    md += [f"| {T} | {m(r, 'both_benign'):.1%} | {m(r, 'both_attack'):.1%} | " + " | ".join(f"{m(r, k):.1f}" for k in ("ceiling", "P2/P2", "P2/P2c", "P2c/P2c")) + f" | {r[0]['test']['P2']} -> {r[0]['test']['P2c']} |" for T, r in B.items()]
    g = m(B["ton"], "P2c/P2c")
    md += ["", "ToN-IoT by the reading rule: **" + ("main reason" if g >= 50 else "contributes" if g - m(B["ton"], "P2/P2") >= 10 else "not the reason") + "**", "", "# B. The 200 source-trained configurations", "",
           "| network | condition | mean | best | ten best by LOSO | below 0.5% | signal | rho (time blocks) |", "|" + "---|" * 8]
    md += [f"| {T} | {p} | {j(x, 'mean', '.1f')} | {j(x, 'best', '.1f')} | {j(x, 'ten', '.1f')} | {j(x, 'below_chance', '.0%')} | {' / '.join(str(q['signal']) for q in x)} | {c3([q['rho'] for q in x]) if 'rho' in x[0] else ''} |" for T, r in P.items() for p, x in r.items()]
    (OUT / "both.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
