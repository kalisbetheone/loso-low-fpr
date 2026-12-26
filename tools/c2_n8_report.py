"""Applies the W (NetFlow v3), N8a and N8b rules of the analysis plan. Refuses incomplete runs.   python -m tools.c2_n8_report"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

import tools.c2_check as C
import tools.c2_e_run as E
from lono.common import load_split
from tools.c2_n5_report import FAMS, IDS, P8, PAPER, View, ci, rho, s3, verdict, whole
from tools.c2_n_run import ALPHA
from tools.c2_rerun import _test_rows_seeded

RULES = {"mc": "mean confidence", "atc": "ATC", "agree": "label agreement", "alarm": "alarm-zone agreement", "loso": "LOSO, for reference"}
DRAWS = np.argsort(np.random.default_rng(20261224).random((20000, len(IDS))), 1)[:, :10]
pct = lambda a: f"{100 * a:g}%"  # noqa: E731


def benign(fam, cfg, seed):
    """Benign flows left after deduplication: in dev_eval of every network and in the seed's test sample of every target."""
    E.MASKS, out = Path("c2/phase5/masks" if fam == "nf" else "c2/phase6/masks"), {}
    for n in FAMS[fam][0]:
        d = load_split(cfg, n, "dev_eval", with_x=False)
        out[("dev", n)] = int((d["y"][E.protocol_rows(n, "dev_eval", d["y"], d["t"], "P2")] == 0).sum())
        if n in FAMS[fam][1]:
            d, b = load_split(cfg, n, "test", with_x=False), (_test_rows_seeded(seed) if seed else C.test_rows)(cfg, n)
            y, t = d["y"][b], d["t"][b]
            out[("test", n)] = int((y[E.protocol_rows(n, "test", y, t, "P2", b)] == 0).sum())
    return out


def rule_scores(V, T):
    """Label-free scores of every configuration (its three-source model) on the unlabeled traffic of T."""
    U = [V.R[(i, tuple(sorted(n for n in V.nets if n != T)))]["unlab"] for i in IDS]
    bits = lambda k: np.array([np.unpackbits(np.frombuffer(base64.b64decode(u[k]), np.uint8))[:u["n"]] for u in U]).astype(np.float32)  # noqa: E731
    others = lambda M: (M.sum(1) - np.diag(M)) / (len(M) - 1)  # noqa: E731
    lab, hot = bits("lab"), bits("hot")
    same = (lab @ lab.T + (1 - lab) @ (1 - lab).T) / lab.shape[1]
    both, k = hot @ hot.T, hot.sum(1)
    union = k[:, None] + k[None] - both
    return {"mc": np.array([u["mc"] for u in U]), "atc": np.array([u["atc"] for u in U]), "agree": others(same),
            "alarm": others(np.divide(both, union, out=np.zeros_like(both), where=union > 0)), "loso": V.loso(T)[0]}


def judge(cells):
    """cells: per seed (rho with CI, top-10 mean, P better than random, P worse than random)."""
    if all(c[0][1] > 0 and c[2] < 0.05 for c in cells):
        return "pass"
    return "harm" if all(c[3] < 0.05 for c in cells) else "-"


def main():
    V = {f: [View(f"{f}_s{s}", f) for s in (0, 1, 2)] for f in ("ext", "nf")}
    L = ["# N8", "", "Reproduction of the NetFlow v3 main runs (largest difference by family): " + "; ".join(f"seed {s} {v.reproduce(s)}" for s, v in enumerate(V["nf"])), "", "## W: whole-network scoring, NetFlow v3", ""]
    l, W = whole("nf", V["nf"], PAPER)
    L += l + ["", "## N8a: sign of rho against the FPR limit (LOSO and target at the same limit)", "", "| target | " + " | ".join("AUC" if a == 1 else pct(a) for a in ALPHA) + " |", "|" + "---|" * (1 + len(ALPHA))]
    nb = {f: [benign(f, v.cfg, s) for s, v in enumerate(V[f])] for f in V}
    sweep, notes, pos = {}, [], np.zeros(len(ALPHA), int)
    for f in V:
        for T in FAMS[f][1]:
            row, S = [], [n for n in FAMS[f][0] if n != T]
            for k, a in enumerate(ALPHA):
                n_t = min(int(a * b[("test", T)]) for b in nb[f])
                cs = [ci(*rho(v.loso(T, k)[0], v.target(T, k))) for v in V[f]]
                ok, vd = n_t >= 50, verdict(cs)
                few = [f"{n} ({int(a * nb[f][0][('dev', n)])})" for n in S if int(a * nb[f][0][("dev", n)]) < 50]
                if few:
                    notes.append(f"{T} at {pct(a)}: fewer than 50 benign flows in range on {', '.join(few)}")
                pos[k] += ok and vd == "positive"
                sweep.setdefault(T, {})[pct(a)] = {"rho": cs, "verdict": vd, "valid": ok, "target_benign_in_range": n_t}
                row.append("<br>".join(map(s3, cs)) + "<br>" + (f"**{vd}**" if ok else f"not valid ({n_t} benign flows)"))
            L.append(f"| {T} | " + " | ".join(row) + " |")
    p = dict(zip(map(pct, ALPHA), map(int, pos)))
    lowonly = min(p["5%"], p["10%"]) >= max(4, p["1%"] + 2)
    never = max(p[pct(a)] for a in ALPHA if a <= 0.1) <= 3
    res = "LOSO UNRELIABLE ONLY AT LOW FPR" if lowonly else "NOT LIMITED TO 1%" if never else "NEITHER STATEMENT"
    L += ["", f"Targets with a positive sign: {p}", "", f"**N8a: {res}**", "", *(f"- {n}" for n in notes),
          "", "## N8b: rules without target labels", "", "Per seed: rho with CI; top-10 detection against the mean of all configurations; one-sided P better / worse than 10 random ones.", "", "| target | rule | seed 0 | seed 1 | seed 2 | result |", "|" + "---|" * 6]
    N8b = {r: {} for r in RULES}
    for f in V:
        for T in FAMS[f][1]:
            Q, tg = [rule_scores(v, T) for v in V[f]], [v.target(T) for v in V[f]]
            for r, name in RULES.items():
                cells = []
                for q, t in zip(Q, tg):
                    top, rnd = float(t[np.argsort(-q[r], kind="stable")[:10]].mean()), t[DRAWS].mean(1)
                    cells.append((ci(*rho(q[r], t)), top, float((1 + (rnd >= top - 1e-12).sum()) / (1 + len(rnd))), float((1 + (rnd <= top + 1e-12).sum()) / (1 + len(rnd)))))
                N8b[r][T] = {"cells": cells, "mean": [float(t.mean()) for t in tg], "result": judge(cells)}
                L.append(f"| {T} | {name} | " + " | ".join(f"{s3(c[0])}<br>{c[1]:.1f} / {t.mean():.1f}<br>P {c[2]:.3f} / {c[3]:.3f}" for c, t in zip(cells, tg)) + f" | **{judge(cells)}** |")
    L.append("")
    use = {}
    for r, name in RULES.items():
        g = [x["result"] for x in N8b[r].values()]
        use[r] = g.count("pass") >= 4 and "harm" not in g
        L.append(f"- {name}: passes {g.count('pass')}/6, harms {g.count('harm')}/6" + ("" if r == "loso" else f" -> **{'USABLE' if use[r] else 'not usable'}**"))
    (P8 / "n8.json").write_text(json.dumps({"W": W, "benign": {f: [{"/".join(k): n for k, n in b.items()} for b in nb[f]] for f in nb}, "N8a": sweep, "positive": p, "N8a_result": res, "notes": notes, "N8b": N8b, "usable": {r: u for r, u in use.items() if r != "loso"}}, indent=1))
    (P8 / "n8.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
