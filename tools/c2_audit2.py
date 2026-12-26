"""R1 and R3 of the analysis plan (stored scores).   python -m tools.c2_audit2 [--workers 6] [--quick]"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import base64  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import betainc, betaln  # noqa: E402

from tools.c2_audit import labels  # noqa: E402
from tools.c2_n5_report import FAMS, IDS, P8, View  # noqa: E402

M = (25, 50, 100, 200, 500)
EPS, ALPHAS = (0.35, 0.40, 0.45, 0.49), (0.1, 0.9)


def low_priority():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)


def load(fam, T, s, rng):
    v = View(f"{fam}_s{s}", fam)
    y = labels(fam, v.cfg, T)
    U = [v.R[(i, tuple(sorted(n for n in v.nets if n != T)))]["unlab"] for i in IDS]
    H = np.array([np.unpackbits(np.frombuffer(base64.b64decode(u["hot"]), np.uint8))[:u["n"]] for u in U])
    k = int(H.sum(1).max())
    for r in H:  # alarms tied at the threshold: fill the budget at random
        d = k - int(r.sum())
        if d:
            r[rng.choice(np.flatnonzero(r == 0), d, replace=False)] = 1
    return H, y, v.target(T), v.loso(T)[0]


def pick(score, rng):
    return int(rng.choice(np.flatnonzero(score >= score.max() - 1e-9 * max(1, abs(score.max())))))


def importance(H, y, t, rng, draws, w, flip=0.0):
    p, out = w / w.sum(), {}
    c, Hf = np.cumsum(p), H.astype(np.float32)
    for m in M:
        r = []
        for _ in range(draws):
            i = np.minimum(np.searchsorted(c, rng.random(m) * c[-1], side="right"), len(y) - 1)
            u, inv = np.unique(i, return_inverse=True)
            lab = y[u] ^ (rng.random(len(u)) < flip)  # one answer per flow, even if drawn twice
            i = i[lab[inv] == 1]
            r.append(t[pick(Hf[:, i] @ (1 / p[i]), rng) if len(i) else rng.integers(len(t))])
        out[m] = float(np.mean(r))
    return out


def acc_curve(order, H, y, t, rng):
    """Return the model with the highest accuracy on the first m labelled flows (ties at random)."""
    ok = np.cumsum(H[:, order] == y[order], 1)
    return {m: float(np.mean([t[pick(ok[:, m - 1].astype(float), rng)] for _ in range(20)])) for m in M if m <= len(order)}


def patterns(H):
    """Flows grouped by which models flag them; groups flagged by none or all say nothing about the ranking."""
    h = H.sum(0)
    f = np.flatnonzero((h > 0) & (h < len(H)))
    _, first, inv = np.unique(np.packbits(H[:, f], 0).T, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return H[:, f[first]].T.astype(np.float64), [list(f[inv == g]) for g in range(len(first))]


def model_selector(P, groups, y, eps, rng, n):
    """Greedy expected posterior entropy with the single-parameter model."""
    groups = [list(rng.permutation(g)) for g in groups]
    left, order = np.array([len(g) for g in groups]), []
    lp, k = np.zeros(P.shape[1]), P.shape[1]
    w1 = P.mean(1)
    a, b = np.log(1 - eps), np.log(eps)
    for _ in range(min(n, left.sum())):
        q = np.exp(lp - lp.max())
        q /= q.sum()
        pl = q * np.log(np.maximum(q, 1e-300))
        A, S1, S = P @ q, P @ pl, pl.sum()
        ent = 0
        for w, A_, S_ in ((w1, A, S1), (1 - w1, 1 - A, S - S1)):
            Z = (1 - eps) * A_ + eps * (1 - A_)
            ent = ent + w * (np.log(Z) - ((1 - eps) * (S_ + A_ * a) + eps * (S - S_ + (1 - A_) * b)) / Z)
        ent[left == 0] = np.inf
        g = int(rng.choice(np.flatnonzero(ent <= ent.min() + 1e-12)))
        i = groups[g].pop()
        left[g] -= 1
        order.append(i)
        lp += np.where(P[g] == y[i], a, b)
    return np.array(order)


def coda(H, P, groups, y, alpha, rng, n, eta=0.01, G=128):
    groups = [list(rng.permutation(g)) for g in groups]
    left = np.array([len(g) for g in groups])
    Hf, K = H.astype(np.float64), len(H)
    cons = Hf.mean(0) > 0.5
    n1 = max(1, cons.sum())
    r1 = Hf[:, cons].sum(1) / n1 if cons.any() else np.full(K, .5)
    r0 = Hf[:, ~cons].sum(1) / (~cons).sum()
    th = 2 * np.stack([np.stack([1 + alpha * (1 - r0), 1 + alpha * r0], 1), np.stack([1 + alpha * (1 - r1), 1 + alpha * r1], 1)], 1)  # model, true, predicted
    x = (np.arange(G) + .5) / G
    share = H.mean(1)
    chosen, order = {}, []

    def beta(a, b):
        a, b = a[:, None], b[:, None]
        return np.exp((a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - betaln(a, b)), betainc(a, b, x)

    def best(F, f):
        lF = np.log(np.maximum(F, 1e-300))
        q = np.exp(lF.sum(0) - lF) * f
        q = q.sum(1)
        return q / q.sum()
    for step in range(1, n + 1):
        N = th / th.sum(2, keepdims=True)
        pi = np.stack([(1 - share) * N[:, 0, 0] + share * N[:, 1, 0], (1 - share) * N[:, 0, 1] + share * N[:, 1, 1]], 1).mean(0)
        pi /= pi.sum()
        px1 = (P @ N[:, 1, 1] + (1 - P) @ N[:, 0, 1]) / K
        px0 = (P @ N[:, 1, 0] + (1 - P) @ N[:, 0, 0]) / K
        px1 = px1 / (px0 + px1)
        base = [beta(th[:, c, c], th[:, c, 1 - c]) for c in (0, 1)]
        ent = 0
        for c, pc in ((1, px1), (0, 1 - px1)):
            v = []
            for da, db in ((eta, 0), (0, eta)):  # prediction equals c / differs
                f, F = beta(th[:, c, c] + da, th[:, c, 1 - c] + db)
                f, F = pi[c] * f + pi[1 - c] * base[1 - c][0], np.maximum(pi[c] * F + pi[1 - c] * base[1 - c][1], 1e-300)
                v.append((np.log(F), f / F))
            C = P if c else 1 - P
            L = C @ v[0][0] + (1 - C) @ v[1][0]
            L = np.exp(L - L.max(1, keepdims=True))
            Q = C * (L @ v[0][1].T) + (1 - C) * (L @ v[1][1].T)
            Q /= Q.sum(1, keepdims=True)
            ent = ent - pc * (Q * np.log(np.maximum(Q, 1e-300))).sum(1)
        ent = np.where(left == 0, np.inf, ent)
        g = int(rng.choice(np.flatnonzero(ent <= ent.min() + 1e-12)))
        i = groups[g].pop()
        left[g] -= 1
        order.append(i)
        c = int(y[i])
        th[np.arange(K), c, H[:, i]] += eta
        if step in M:
            b = [beta(th[:, c, c], th[:, c, 1 - c]) for c in (0, 1)]
            chosen[step] = best(np.maximum(pi[0] * b[0][1] + pi[1] * b[1][1], 1e-300), pi[0] * b[0][0] + pi[1] * b[1][0])
    return chosen, order


def cell(a):
    fam, T, s, part, quick = a
    t0, rng = time.time(), np.random.default_rng([20261223, s, sorted("insdn usb hikari cic17 unsw ton".split()).index(T), part])
    H, y, t, L = load(fam, T, s, np.random.default_rng([7, s]))
    h, D = H.mean(0), 50 if quick else 500
    r = {}
    if part == 0:
        r = {"mean": float(t.mean()), "best": float(t.max()), "loso1": float(t[np.argsort(-L, kind="stable")[0]])}
        full = (H @ y).astype(float)
        r["all_labels"] = float(t[full == full.max()].mean())
        r["ours"] = importance(H, y, t, rng, D, h * (1 - h))
        r["random"] = importance(H, y, t, rng, D, np.ones(len(y)))
        q = [acc_curve(np.lexsort((rng.random(len(h)), np.abs(h - .5)))[:500], H, y, t, rng) for _ in range(5 if quick else 20)]
        r["uncertainty"] = {m: float(np.mean([x[m] for x in q])) for m in q[0]}
        for f in (0.05, 0.10):
            r[f"flip{f:g}"] = importance(H, y, t, rng, D, h * (1 - h), f)
        p, cur = np.flatnonzero(y == 1), []
        for _ in range(10):  # attacks at 0.1%
            keep = np.ones(len(y), bool)
            keep[p] = False
            keep[rng.choice(p, max(1, round((len(y) - len(p)) * 0.001 / 0.999)), replace=False)] = True
            cur.append(importance(H[:, keep], y[keep], t, rng, D // 10, (h * (1 - h))[keep]))
        r["rare"] = {m: float(np.mean([c[m] for c in cur])) for m in M}
    else:
        P, groups = patterns(H)
        if part == 1:
            for e in EPS:
                q = [acc_curve(model_selector(P, groups, y, e, rng, 100 if quick else 500), H, y, t, rng) for _ in range(1 if quick else 5)]
                r[f"ms{e:g}"] = {m: float(np.mean([x[m] for x in q if m in x])) for m in q[0]}
        else:
            for al in ALPHAS:
                q = [coda(H, P, groups, y, al, rng, 25 if quick else 100)[0] for _ in range(1 if quick else 3)]
                r[f"coda{al:g}"] = {m: float(np.mean([t[pick(x[m], rng)] for x in q])) for m in q[0]}
        r["patterns"] = len(P)
    r["seconds"] = {part: time.time() - t0}
    return T, s, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    jobs = [(f, T, s, p, a.quick) for p in (2, 1, 0) for f in FAMS for T in FAMS[f][1] for s in range(1 if a.quick else 3)]
    R = {}
    with ProcessPoolExecutor(a.workers, initializer=low_priority) as ex:
        for T, s, r in ex.map(cell, jobs):
            q = R.setdefault(T, {}).setdefault(s, {})
            sec = {**q.get("seconds", {}), **r.pop("seconds")}
            q.update(r)
            q["seconds"] = sec
    if a.quick:
        print(json.dumps(R, indent=0)[:6000])
        return
    P = lambda T, k, m=None: float(np.mean([R[T][s][k] if m is None else R[T][s][k][m] for s in R[T]]))  # noqa: E731
    names = ["ours", "random", "uncertainty", *(f"ms{e:g}" for e in EPS), *(f"coda{x:g}" for x in ALPHAS)]
    print("| target | mean / LOSO top-1 / best / all labels | m | " + " | ".join(names) + " | 5% flips | 10% flips | attacks 0.1% |")
    for T in R:
        for m in M:
            c = lambda k: f"{P(T, k, m):.1f}" if m in R[T][0][k] else ""  # noqa: E731
            print(f"| {T} | {P(T, 'mean'):.1f} / {P(T, 'loso1'):.1f} / {P(T, 'best'):.1f} / {P(T, 'all_labels'):.1f} | {m} | " + " | ".join(map(c, names)) + f" | {c('flip0.05')} | {c('flip0.1')} | {c('rare')} |")
    verdict = {}
    for k, opts in (("uncertainty", ["uncertainty"]), ("Model Selector", [n for n in names if n[:2] == "ms"]), ("CODA", [n for n in names if n[:4] == "coda"])):
        best = max(opts, key=lambda o: np.mean([P(T, o, 100) for T in R]))
        per = {T: max(P(T, o, 100) for o in opts) for T in R}
        n_all, n_each = sum(P(T, "ours", 100) >= P(T, best, 100) - 2 for T in R), sum(P(T, "ours", 100) >= per[T] - 2 for T in R)
        verdict[k] = {"best_setting": best, "ours_holds": n_all, "ours_holds_vs_best_setting_per_target": n_each}
    for k in ("flip0.05", "flip0.1", "rare"):
        verdict[k] = {m: sum(all(R[T][s][k][m] > max(R[T][s]["mean"], R[T][s]["loso1"]) for s in R[T]) for T in R) for m in (100, 500)}
    print(json.dumps(verdict, indent=1))
    (P8 / "audit2.json").write_text(json.dumps({"R": R, "verdict": verdict}, indent=1))


if __name__ == "__main__":
    main()
