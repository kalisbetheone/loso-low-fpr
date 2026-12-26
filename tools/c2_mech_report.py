"""Applies the rules of the analysis plan. Refuses incomplete runs.   python -m tools.c2_mech_report"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tools.c2_check import configs
from tools.c2_phase2 import load_rows, tpr_of

P7, B = Path("c2/phase7"), 2000
IDS = [c["id"] for c in configs()[::2]]
IDX = np.random.default_rng(20261222).integers(0, len(IDS), (B, len(IDS)))


def rho(a, b):
    """Spearman: point estimate and bootstrap draws over configurations (paired across calls)."""
    r = lambda x: rankdata(x, axis=-1)  # noqa: E731
    def f(x, y):
        x, y = r(x), r(y)
        x, y = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
        with np.errstate(all="ignore"):
            return (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1))
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(f(a, b)), f(a[IDX], b[IDX])


def ci(p, d):
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return [float(p), float(lo), float(hi)]


s = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731


def rows(p, n):
    R = [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]
    if len(R) != n:
        raise SystemExit(f"incomplete: {p} {len(R)}/{n}")
    return {(r["cfg"], tuple(sorted(r["train"]))): r["res"] for r in R}


def main():
    L, out = ["# Mechanism checks", "", "## H1: swap", "", "| train | T | v | r_B (target benign kept) | r_A (target attacks kept) | r_B - r_A | same model, T vs v |", "|" + "---|" * 7], {}
    R, wins, sig, neg, nsig = rows(P7 / "e6/raw2.jsonl", 600), 0, 0, 0, 0
    nets = ["cic17", "hikari", "insdn", "usb"]
    for tr in sorted({k[1] for k in R}):
        o = [n for n in nets if n not in tr]
        g = lambda b, a: [R[(i, tr)][f"b:{b}|a:{a}"] for i in IDS]  # noqa: E731
        for T, v in (o, o[::-1]):
            b, a, d = rho(g(T, T), g(T, v)), rho(g(T, T), g(v, T)), rho(g(T, T), g(v, v))
            c = ci(b[0] - a[0], b[1] - a[1])
            wins, sig, neg, nsig = wins + (c[0] > 0), sig + (c[1] > 0), neg + (c[0] < 0), nsig + (c[2] < 0)
            L.append(f"| {'+'.join(tr)} | {T} | {v} | {s(ci(*b))} | {s(ci(*a))} | {s(c)} | {s(ci(*d))} |")
    h1 = "BENIGN SIDE" if wins >= 9 and sig >= 6 else "ATTACK SIDE" if neg >= 9 and nsig >= 6 else "NEITHER"
    L += ["", f"**H1: {h1} (r_B > r_A in {wins}/12, CI above 0 in {sig}; below 0 in {neg}, CI below in {nsig})**", "", "## H2: source attacks scored against target traffic", "",
          "| family | T | spread | LOSO | iid | source attacks + target benign | same, 1% attacks mixed in | realistic - LOSO | realistic - iid | source benign + target attacks | detection top-1 / top-10 / mean / best (LOSO top-10) |", "|" + "---|" * 11]
    ok = {}
    for fam, nn, sel in (("e6", nets, "c2/phase6/p2_s0/raw.jsonl"), ("nf", ["unsw", "ton", "bot", "cic18"], "c2/phase5/p2_s0/raw.jsonl")):
        TT = nn if fam == "e6" else ["unsw", "ton"]
        Q, S0 = rows(P7 / fam / "raw3.jsonl", 100 * len(TT)), load_rows(Path(sel))
        for T in TT:
            S = tuple(sorted(n for n in nn if n != T))
            q = [Q[(i, S)] for i in IDS]
            t = np.array([x["target"] for x in q])
            loso = np.array([np.nanmean(np.concatenate([S0[(i, tuple(x for x in S if x != v))]["res"][f"loso:{v}"] for v in S])) for i in IDS])
            m = {k: np.array([np.nanmean(x[k]) for x in q]) for k in ("iid", "src_attack", "src_attack_mix", "src_benign")}
            r = {k: rho(v, t) for k, v in {**m, "loso": loso}.items()}
            dl, di = ci(r["src_attack_mix"][0] - r["loso"][0], r["src_attack_mix"][1] - r["loso"][1]), ci(r["src_attack_mix"][0] - r["iid"][0], r["src_attack_mix"][1] - r["iid"][1])
            sp, tt = float(np.percentile(t, 90) - np.percentile(t, 10)), np.array([100 * tpr_of(x) for x in t])
            o, ol = np.argsort(-m["src_attack_mix"], kind="stable"), np.argsort(-loso, kind="stable")
            ok[T] = {"spread": sp, "positive": ci(*r["src_attack_mix"])[1] > 0, "beats_loso": dl[1] > 0, "beats_iid": di[1] > 0}
            out[T] = {**ok[T], **{k: ci(*v) for k, v in r.items()}, "minus_loso": dl, "minus_iid": di}
            L.append(f"| {fam} | {T} | {sp:.3f} | {s(ci(*r['loso']))} | {s(ci(*r['iid']))} | {s(ci(*r['src_attack']))} | {s(ci(*r['src_attack_mix']))} | {s(dl)} | {s(di)} | {s(ci(*r['src_benign']))} | "
                     f"{tt[o[0]]:.1f} / {tt[o[:10]].mean():.1f} / {tt.mean():.1f} / {tt.max():.1f} ({tt[ol[:10]].mean():.1f}) |")
    e = [T for T in nets if ok[T]["spread"] >= .01]
    h2 = sum(ok[T]["positive"] for T in e) >= 3 and sum(ok[T]["beats_loso"] for T in e) >= 3
    ctrl = [T for T in e if ok[T]["beats_iid"]]
    L += ["", f"**H2 on E6: {'SUPPORTED' if h2 else 'NOT SUPPORTED'}; beats iid on {ctrl}; NF-v3: { {T: ok[T] for T in ('unsw', 'ton')} }**",
          "", f"**Mechanism: {'YES' if h1 == 'BENIGN SIDE' and h2 else 'NO COMMON MECHANISM ESTABLISHED'}**"]
    (P7 / "report.md").write_text("\n".join(L), encoding="utf-8")
    (P7 / "results.json").write_text(json.dumps({"h1": h1, "h2": bool(h2), "targets": out}, indent=1, default=bool))
    print("\n".join(L))


if __name__ == "__main__":
    main()
