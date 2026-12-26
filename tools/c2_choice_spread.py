"""Post hoc: does the LOSO correlation move more with the evaluation choice than with the training seed?

Compares standard deviations, not ranges (three seeds against many choices would favour the choices).
    python -m tools.c2_choice_spread   -> c2/phase8/choice_spread.json
"""
import json
from pathlib import Path

import numpy as np

P = Path("c2/phase8")
N, W5, W8 = json.loads((P / "n123.json").read_text()), json.loads((P / "n5.json").read_text())["W"], json.loads((P / "n8.json").read_text())["W"]
first = lambda v: v[0] if isinstance(v, list) else v  # noqa: E731
out = {}
print("| target | plausible choices: min..max (seed 0) | SD choices | SD seeds | ratio | with diagnostic choices: min..max | SD choices | SD seeds | plausible choices whose three-seed mean is < 0 |")
print("|" + "---|" * 9)
for T, d in N.items():
    S, whole = d["seeds"], (W5.get(T) or W8.get(T))["rho"]
    A = {"blocks": [s["base"][0] for s in S], "whole": [w[0] for w in whole], "equal_families": [s["equal"][0] for s in S],
         **{r: [first(s["rules"][r]["rho"]) for s in S] for r in S[0]["rules"]}}
    B = {**A, **{f"no_{k}": [first(s["drop"][k]) for s in S] for k in S[0]["drop"]}, **{f"no_{k}": [first(s["drop_net"][k]) for s in S] for k in S[0]["drop_net"]}}

    def sds(C):
        M = np.array(list(C.values()))  # choices x seeds
        e = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
        ms_c, ms_e = M.shape[1] * M.mean(1).var(ddof=1), (e ** 2).sum() / ((M.shape[0] - 1) * (M.shape[1] - 1))
        return float(np.sqrt(max(0, (ms_c - ms_e) / M.shape[1]))), float(np.sqrt(M.var(axis=1, ddof=1).mean()))
    a, b = sds(A), sds(B)
    r0 = lambda C: f"{min(v[0] for v in C.values()):+.2f}..{max(v[0] for v in C.values()):+.2f}"  # noqa: E731
    neg = sum(np.mean(v) < 0 for v in A.values())
    out[T] = {"plausible": A, "all": B, "sd_plausible": a, "sd_all": b, "negative": neg}
    print(f"| {T} | {r0(A)} | {a[0]:.3f} | {a[1]:.3f} | {a[0] / a[1]:.1f} | {r0(B)} ({len(B)}) | {b[0]:.3f} | {b[1]:.3f} | {neg}/{len(A)} |")
(P / "choice_spread.json").write_text(json.dumps(out, indent=1, default=int))
for T in out:
    print(T, {k: [round(x, 2) for x in v] for k, v in out[T]["plausible"].items()})
