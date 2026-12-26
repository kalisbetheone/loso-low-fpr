"""Feasibility check of the analysis plan: choose a detector by labelling a few alarms on the target.   python -m tools.c2_audit"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

import tools.c2_check as C
import tools.c2_e_run as E
from lono.common import load_split
from tools.c2_n5_report import FAMS, IDS, P8, View

M, DRAWS = (25, 50, 100, 200, 500), 500


def labels(fam, cfg, T):
    """Labels of the unlabelled target sample used by c2_n_run (all benign, attacks drawn to 1%)."""
    E.MASKS = Path("c2/phase5/masks" if fam == "nf" else "c2/phase6/masks")
    d = load_split(cfg, T, "dev_eval", with_x=False)
    y = d["y"][E.protocol_rows(T, "dev_eval", d["y"], d["t"], "P2")]
    b, p = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    k = min(len(p), int(round(len(b) * 0.01 / 0.99)))
    return y[np.sort(np.r_[b, np.random.default_rng(C.SEED + 7).choice(p, k, replace=False)])]


def main():
    rng, out = np.random.default_rng(20261223), {}
    for fam in ("ext", "nf"):
        V = [View(f"{fam}_s{s}", fam) for s in range(3)]
        for T in FAMS[fam][1]:
            y = labels(fam, V[0].cfg, T)
            for s, v in enumerate(V):
                key = tuple(sorted(n for n in v.nets if n != T))
                U = [v.R[(i, key)]["unlab"] for i in IDS]
                assert U[0]["n"] == len(y)
                H = np.array([np.unpackbits(np.frombuffer(base64.b64decode(u["hot"]), np.uint8))[:u["n"]] for u in U]).astype(np.float32)
                t, L = v.target(T), v.loso(T)[0]
                h = H.mean(0)
                q = {"mean": float(t.mean()), "best": float(t.max()), "loso1": float(t[np.argsort(-L, kind="stable")[0]]),
                     "attacks": int(y.sum()), "n": len(y), "attacks_reachable": int(((h > 0) & (y == 1)).sum())}
                full = H @ y
                q["all_labels"] = float(t[full == full.max()].mean())
                for name, w in (("disagree", h * (1 - h)), ("random", np.ones(len(y)))):
                    p = w / w.sum()
                    for m in M:
                        r, hit = [], []
                        for _ in range(DRAWS):
                            i = rng.choice(len(y), m, p=p)
                            i = i[y[i] == 1]
                            hit.append(len(i))
                            e = H[:, i] @ (1 / p[i]) if len(i) else np.zeros(len(t))
                            r.append(t[rng.choice(np.flatnonzero(e >= e.max() * (1 - 1e-9)))])
                        q[f"{name}/{m}"] = [float(np.mean(r)), *map(float, np.percentile(r, [10, 90])), float(np.mean(hit))]
                out.setdefault(T, []).append(q)
    a = b = 0
    print("detection (%) on the target test set, mean of three seeds; [10th, 90th percentile over draws], attacks found")
    for T, Q in out.items():
        g = lambda k, j=None: np.mean([x[k] if j is None else x[k][j] for x in Q])  # noqa: E731
        win = all(x["disagree/100"][0] > max(x["mean"], x["loso1"]) for x in Q)
        gap = (g("disagree/100", 0) - g("mean")) / (g("best") - g("mean"))
        a, b = a + win, b + (gap >= 0.5)
        print(f"\n{T}: mean {g('mean'):.1f} | LOSO top-1 {g('loso1'):.1f} | best {g('best'):.1f} | all labels {g('all_labels'):.1f} | n {Q[0]['n']}, attacks {Q[0]['attacks']}, flagged by any {Q[0]['attacks_reachable']} | wins in all seeds: {win}, gap closed {100 * gap:.0f}%")
        for name in ("disagree", "random"):
            print(f"  {name:8s} " + "  ".join(f"m={m}: {g(f'{name}/{m}', 0):.1f} [{g(f'{name}/{m}', 1):.0f}, {g(f'{name}/{m}', 2):.0f}] ({g(f'{name}/{m}', 3):.0f})" for m in M))
    res = "GO" if a >= 5 and b >= 4 else "PARTLY" if a >= 5 else "NO-GO"
    print(f"\nbeats random and LOSO in all seeds: {a}/6; closes half the gap: {b}/6 -> {res}")
    (P8 / "audit.json").write_text(json.dumps({"result": res, "targets": out}, indent=1))


if __name__ == "__main__":
    main()
