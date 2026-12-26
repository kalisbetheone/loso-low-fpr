"""Applies the W, N5a and N5b rules of the analysis plan. Refuses incomplete runs.   python -m tools.c2_n5_report"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from lono.common import cache_dir, load_exp
from tools.c2_check import configs
from tools.c2_classes import CAT_OF
from tools.c2_phase2 import load_rows, tpr_of

P8, B, A1 = Path("c2/phase8"), 2000, 2  # A1: index of alpha = 1%
IDS = [c["id"] for c in configs()]
IDX = np.random.default_rng(20261223).integers(0, len(IDS), (B, len(IDS)))
FAMS = {"ext": (["cic17", "hikari", "insdn", "usb"], ["insdn", "usb", "hikari", "cic17"], "c2/phase6", "configs/external.yaml", 2000),
        "nf": (["unsw", "ton", "bot", "cic18"], ["unsw", "ton"], "c2/phase5", "configs/experiment.yaml", 1400)}
s3 = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731


def rho(a, b):
    """Spearman: point estimate and bootstrap draws over configurations (paired across calls)."""
    def f(x, y):
        x, y = rankdata(x, axis=-1), rankdata(y, axis=-1)
        x, y = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
        with np.errstate(all="ignore"):
            return (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1))
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(f(a, b)), f(a[IDX], b[IDX])


def ci(p, d):
    return [float(p), *map(float, np.nanpercentile(d, [2.5, 97.5]))]


sign = lambda v: "neg" if v[2] < 0 else "pos" if v[1] > 0 else "0"  # noqa: E731


def verdict(cs):
    s = {sign(c) for c in cs}
    return {"neg": "negative", "pos": "positive", "0": "inconclusive"}[s.pop()] if len(s) == 1 else "not stable"


def runs(name, n):
    R = {(r["cfg"], tuple(sorted(r["train"]))): r["res"] for r in map(json.loads, (P8 / name / "raw.jsonl").read_text().splitlines())}
    if len(R) != n:
        raise SystemExit(f"incomplete: {name} {len(R)}/{n}")
    return R


class View:
    """Detection (%) per configuration on a network, for a chosen set of attack classes."""

    def __init__(self, name, fam):
        self.nets, self.targets, self.old, exp, n = FAMS[fam]
        self.R, self.cfg = runs(name, n), load_exp(exp)
        self.names = {(k, s): json.loads((cache_dir(self.cfg) / f"{k}_{s}_a.json").read_text()) for k in self.nets
                      for s in (("dev_eval", "test") if k in self.targets else ("dev_eval",))}

    def cats(self, net, split, d):
        nm = self.names[(net, "dev_eval" if split == "dev" else "test")]
        return {c: CAT_OF.get(nm[int(c)], "other") for c in d}

    def score(self, train, net, split, keep=None, a=A1):
        train, out = tuple(sorted(train)), []
        for i in IDS:
            d = self.R[(i, train)][split][net]
            if keep is not None:
                k = self.cats(net, split, d)
                d = {c: v for c, v in d.items() if k[c] in keep}
            w = np.array([v[0] for v in d.values()], float)
            out.append(100 * float(w @ np.array([v[1 + a] for v in d.values()])) / w.sum() if len(w) else np.nan)
        return np.array(out)

    def counts(self, net, split, train):
        d, out = self.R[(IDS[0], tuple(sorted(train)))][split][net], {}
        for c, k in self.cats(net, split, d).items():
            out[k] = out.get(k, 0) + d[c][0]
        return out

    def loso(self, T, a=A1, keep=None):
        S = [n for n in self.nets if n != T]
        U = np.array([self.score([n for n in S if n != v], v, "dev", keep, a) for v in S])
        return np.nanmean(U, 0), dict(zip(S, U))

    def target(self, T, a=A1):
        return self.score([n for n in self.nets if n != T], T, "test", None, a)

    def reproduce(self, seed):
        O, mx = load_rows(Path(f"{self.old}/p2_s{seed}/raw.jsonl")), {}
        for (i, tr), r in self.R.items():
            f, o = i.rstrip("0123456789"), O[(i, tr)]["res"]
            for n, b in r["blocks"].items():
                if f"loso:{n}" in o:
                    mx[f] = max(mx.get(f, 0), float(np.nanmax(np.abs(np.array(b, float) - np.array(o[f"loso:{n}"], float)))))
            if len(tr) == 3:
                for n, t in r["target"].items():
                    mx[f] = max(mx.get(f, 0), abs(t - o[f"target:{n}"]))
        return mx


def whole(fam, V, old_lab):
    """W: sign of rho when each held-out network is scored once as a whole."""
    L, out = ["| target | seed 0 | seed 1 | seed 2 | whole network | by blocks (paper) | top-10 whole / mean |", "|" + "---|" * 7], {}
    for T in FAMS[fam][1]:
        cs, tops = [], []
        for v in V:
            l, t = v.loso(T)[0], v.target(T)
            cs.append(ci(*rho(l, t)))
            tops.append((float(t[np.argsort(-l, kind="stable")[:10]].mean()), float(t.mean())))
        out[T] = {"rho": cs, "verdict": verdict(cs), "top10": tops}
        L.append(f"| {T} | " + " | ".join(map(s3, cs)) + f" | **{verdict(cs)}** | {old_lab[T]} | " + ", ".join(f"{a:.1f}/{b:.1f}" for a, b in tops) + " |")
    return L, out


PAPER = {"insdn": "negative", "usb": "negative", "hikari": "not stable", "cic17": "positive", "unsw": "inconclusive/not stable", "ton": "inconclusive/not stable"}


def main():
    V = [View(f"ext_s{s}", "ext") for s in (0, 1, 2)]
    L = ["# W and N5", "", "Reproduction of the main runs (largest difference by family): " + "; ".join(f"seed {s} {v.reproduce(s)}" for s, v in enumerate(V)), "", "## W: whole-network scoring", ""]
    l, W = whole("ext", V, PAPER)
    L += l + ["", "## N5a: attack types (same two-source model on v and T)", "", "| T | v | shared types | r_all | r_match | r_match - r_all | valid | r shared T - r unshared T |", "|" + "---|" * 8]
    nets, cells = FAMS["ext"][0], []
    for T in FAMS["ext"][1]:
        for v in (n for n in nets if n != T):
            tr = [n for n in nets if n not in (T, v)]
            have = {n: {k for k in V[0].counts(n, "dev", tr) if k != "other" and all(min(x.counts(n, "dev", tr).get(k, 0), x.counts(n, "test", tr).get(k, 0)) >= 200 for x in V)} for n in (T, v)}
            sh, un = have[T] & have[v], have[T] - have[v]
            if not sh:
                L.append(f"| {T} | {v} | none | | | | | |")
                continue
            c = {"T": T, "v": v, "shared": sorted(sh), "unshared": sorted(un), "all": [], "match": [], "gain": [], "diff": [], "spread": []}
            for x in V:
                va, ta, vm, tm = x.score(tr, v, "dev"), x.score(tr, T, "test"), x.score(tr, v, "dev", sh), x.score(tr, T, "test", sh)
                sp = min(float(np.percentile(z, 90) - np.percentile(z, 10)) for z in (va, ta, vm, tm))
                ra, rm = rho(va, ta), rho(vm, tm)
                c["all"].append(ci(*ra)); c["match"].append(ci(*rm)); c["gain"].append(ci(rm[0] - ra[0], rm[1] - ra[1])); c["spread"].append(sp)
                if un:
                    a, b = rho(va, tm), rho(va, x.score(tr, T, "test", un))
                    c["diff"].append(ci(a[0] - b[0], a[1] - b[1]))
            c["valid"] = min(c["spread"]) >= 1
            cells.append(c)
            j = lambda k: "<br>".join(map(s3, c[k]))  # noqa: E731
            L.append(f"| {T} | {v} | {', '.join(sorted(sh))} | {j('all')} | {j('match')} | {j('gain')} | {'yes' if c['valid'] else 'no'} ({min(c['spread']):.1f}) | {j('diff')} |")
    ok = [c for c in cells if c["valid"]]
    n1 = sum(all(z[1] > 0 for z in c["match"]) for c in ok)
    n2 = sum(all(z[1] > 0 for z in c["gain"]) for c in ok)
    res = "NO CONCLUSION" if len(ok) < 6 else "SUPPORTED" if n1 >= 0.75 * len(ok) and n2 >= 0.5 * len(ok) else "PARTLY SUPPORTED" if n1 >= 0.75 * len(ok) else "NOT SUPPORTED"
    L += ["", f"**N5a: {res}** (valid cells {len(ok)}; r_match > 0 in {n1}; better than r_all in {n2})", "", "Diagnosis: LOSO on the attack types of the target only", ""]
    diag = {}
    for T in FAMS["ext"][1]:
        S3 = [n for n in nets if n != T]
        have = {k for k, n in V[0].counts(T, "test", S3).items() if n >= 200 and k != "other"}
        diag[T] = [ci(*rho(x.loso(T, keep=have)[0], x.target(T))) for x in V]
        L.append(f"- {T} ({', '.join(sorted(have))}): " + " / ".join(map(s3, diag[T])))
    L += ["", "## N5b: time split within classes (seed 0, whole-network scoring)", "", "| target | main | time split | difference | changed |", "|" + "---|" * 5]
    X, tm = View("ext_time", "ext"), {}
    for T in FAMS["ext"][1]:
        a, b = rho(V[0].loso(T)[0], V[0].target(T)), rho(X.loso(T)[0], X.target(T))
        ca, cb, d = ci(*a), ci(*b), ci(b[0] - a[0], b[1] - a[1])
        ch = (d[1] > 0 or d[2] < 0) and sign(ca) != sign(cb)
        tm[T] = {"main": ca, "time": cb, "diff": d, "changed": ch}
        L.append(f"| {T} | {s3(ca)} | {s3(cb)} | {s3(d)} | {'YES' if ch else 'no'} |")
    L += ["", f"**N5b: {'STABLE' if not any(x['changed'] for x in tm.values()) else 'CHANGED on ' + ', '.join(k for k, x in tm.items() if x['changed'])}**"]
    (P8 / "n5.json").write_text(json.dumps({"W": W, "cells": cells, "N5a": res, "diagnosis": diag, "N5b": tm}, indent=1))
    (P8 / "n5.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
