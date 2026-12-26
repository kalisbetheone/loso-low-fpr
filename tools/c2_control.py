"""Control for tools.c2_nolen: remove 14 other features instead of the 14 length and byte features, target CIC-IDS2017 only.

Sets: "time" (the 14 inter-arrival features, seeds 0-2) and r00..r20 (14 of the 25 other features at random, one seed each, 0/1/2 in turn).
Every set keeps the length and byte features. Data: the package of c2_nolen (NOLEN_PKG, default ./nolen_pkg).
    python -m tools.c2_control check --part S | run --out <dir> [--part K --parts N]
    python -m tools.c2_control test <dir with seed*.jsonl of c2_nolen>      (the report code on the stored length ablation)
    python -m tools.c2_control report <dir with control*.jsonl>   -> c2/phase9/control.{json,md}
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_nolen as N  # noqa: E402

N.PKG = Path(os.environ.get("NOLEN_PKG", "nolen_pkg"))
T, S = "cic17", ("hikari", "insdn", "usb")
TRAINS = [*itertools.combinations(S, 2), S]
OTHER = np.setdiff1d(np.arange(39), N.DROP)
_g = np.random.default_rng(20261240)
SETS = {"time": np.arange(16, 30), **{f"r{k:02d}": np.sort(_g.choice(OTHER, 14, replace=False)) for k in range(21)}}
UNITS = [("time", s) for s in range(3)] + [(f"r{k:02d}", k % 3) for k in range(21)]
_o = sorted(UNITS, key=lambda u: u[1])  # by seed; two machines with 8 cores take ten units each, one with 4 cores takes four
SHARES = [_o[:8] + _o[16:18], _o[8:16] + _o[18:20], _o[20:]]
assert sorted(sum(SHARES, [])) == sorted(UNITS)
N.KEEP.update({n: np.setdiff1d(np.arange(39), d) for n, d in SETS.items()})
assert len({tuple(d) for d in SETS.values()}) == 22 and all(len(d) == 14 and not set(d) & set(N.DROP) for d in SETS.values())


def job(u, cid, train):
    r = N.job(cid, train, u[1], u[0])
    return {"set": u[0], "s": u[1], "cfg": cid, "train": list(train), "dev": {n: r["dev"][n] for n in S if n in r["dev"]}, "blocks": {n: r["blocks"][n] for n in S if n in r["blocks"]}, "test": r["test"]}


def jobs(units):
    """Unit by unit, so that workers rarely load another seed; shuffled inside a unit."""
    out = []
    for k, u in enumerate(units):
        a = [(u, c["id"], t) for c in N.C.configs() for t in TRAINS]
        out += [a[i] for i in np.random.default_rng([5, k]).permutation(len(a))]
    return out


def key(r):
    return r["set"], r["s"], r["cfg"], tuple(r["train"])


def low():
    if os.name == "nt":  # below-normal priority; workers inherit it
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        assert k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


def run(a):
    low()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    f = Path(a.out) / f"control{a.part}of{a.parts}.jsonl"
    done = {key(r) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    todo = [j for j in jobs(SHARES[a.part] if a.parts == 3 else UNITS) if (*j[0], *j[1:]) not in done][:a.limit]
    print(f"part {a.part}/{a.parts}: {len(todo)} runs to do, {len(done)} done", flush=True)
    t0, buf = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, q in enumerate(as_completed([ex.submit(job, *j) for j in todo]), 1):
            buf.append(json.dumps(q.result()) + "\n")
            late = time.time() - t0 > 3600 * a.hours
            if k % 40 == 0 or k == len(todo) or late:
                with open(f, "a", encoding="utf-8") as fh:
                    fh.write("".join(buf))
                buf, e = [], time.time() - t0
                print(f"{k}/{len(todo)}  {e / 60:.0f} min, left ~{e / k * (len(todo) - k) / 60:.0f} min", flush=True)
            if late and k < len(todo):
                ex.shutdown(wait=True, cancel_futures=True)
                print("TIME LIMIT, NOT DONE: run again to continue")
                raise SystemExit(3)
    print("DONE")


def advantage(t, L):
    """Ten best minus mean of 200 in one seed, for the six averages."""
    return {h: float(t[np.argsort(-l, kind="stable")[:10]].mean() - t.mean()) for h, l in L.items()}


def unit(R, u):
    """Detection and the six LOSO scores of one (set, seed), computed as in c2_nolen.report."""
    from tools.c2_n5_report import IDS
    from tools.c2_pool import averages
    num = lambda b: np.array([np.nan if v is None else v for v in b], float)  # noqa: E731
    rows = [[R[(*u, i, tuple(m for m in S if m != n))] for n in S] for i in IDS]
    net = np.round([[np.nanmean(num(r["blocks"][n])) for r, n in zip(q, S)] for q in rows], 9)
    dev = np.round([[r["dev"][n] for r, n in zip(q, S)] for q in rows], 9)
    L = {"blocks": np.round([np.nanmean(np.concatenate([num(r["blocks"][n]) for r, n in zip(q, S)])) for q in rows], 9), "whole": np.round([np.mean([r["dev"][n] for r, n in zip(q, S)]) for q in rows], 9)}
    L["rank"], L["z"] = averages(net)
    L["wrank"], L["wz"] = averages(dev)
    return np.round([R[(*u, i, S)]["test"][T] for i in IDS], 9), L


def stored():
    with np.load("c2/phase9/nolen_input.npz") as z:
        return {w: [(z[f"{w}/t/{T}"][s], {h: z[f"{w}/L/{T}/{h}"][s] for h in ("blocks", "rank", "z", "whole", "wrank", "wz")}) for s in range(3)] for w in ("with", "without")}


def test(src):
    old, R = stored()["without"], {}
    for f in Path(src).glob("seed*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            if not r["full"]:
                R[("length", r["s"], r["cfg"], tuple(r["train"]))] = r
    for s in range(3):
        t, L = unit(R, ("length", s))
        assert np.array_equal(t, old[s][0]) and all(np.array_equal(L[h], old[s][1][h]) for h in L), s
        print("seed", s, "identical to the stored length ablation; mean advantage", round(np.mean(list(advantage(t, L).values())), 2))


def report(src):
    R = {key(r): r for f in sorted(Path(src).rglob("control*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}
    miss = [j for j in jobs(UNITS) if (*j[0], *j[1:]) not in R]
    if miss:
        raise SystemExit(f"incomplete: {len(miss)} of {len(jobs(UNITS))} missing")
    from tools.ext_prepare import FEATURES
    old = stored()
    ref = {w: [float(np.mean(list(advantage(*x).values()))) for x in v] for w, v in old.items()}
    out = []
    for u in UNITS:
        t, L = unit(R, u)
        a = advantage(t, L)
        A = float(np.mean(list(a.values())))
        out.append({"set": u[0], "seed": u[1], "removed": [FEATURES[i] for i in SETS[u[0]]], "mean": float(t.mean()), "best": float(t.max()), "advantage": A, "by_average": a, "ratio": float(A / t.mean() + 1) if t.mean() > 0 else None,
                    "full": ref["with"][u[1]], "length": ref["without"][u[1]], "lost": A < ref["with"][u[1]] / 2, "as_bad": A <= ref["without"][u[1]] + 1e-6})
    rnd, tim = [x for x in out if x["set"] != "time"], [x for x in out if x["set"] == "time"]
    lost, bad, keep = sum(x["lost"] for x in rnd), sum(x["as_bad"] for x in rnd), float(np.mean([x["advantage"] for x in tim]) / np.mean(ref["with"]))
    v = "NOT SPECIFIC" if lost >= 11 or bad >= 5 else "SPECIFIC" if bad == 0 and lost <= 5 and keep >= .5 else "UNCLEAR"
    low_mean, len_mean = min(x["mean"] for x in out), float(np.mean([x[0].mean() for x in old["without"]]))
    md = ["# Control: 14 other features removed, target CIC-IDS2017 (post hoc)", "", f"**{v}**: benefit lost in {lost}/21 random sets, as bad as without lengths in {bad}/21 (one-sided p = {(1 + bad) / 22:.3f}); the time block keeps {100 * keep:.0f}% of the advantage.", "",
          f"Lowest mean detection among the control sets: {low_mean:.1f}%; without lengths: {len_mean:.1f}%.", "", "| set | seed | mean of 200 | best | advantage | with all features | without lengths | lost | as bad |", "|" + "---|" * 9]
    md += [f"| {x['set']} | {x['seed']} | {x['mean']:.1f} | {x['best']:.1f} | {x['advantage']:+.1f} | {x['full']:+.1f} | {x['length']:+.1f} | {'yes' if x['lost'] else ''} | {'yes' if x['as_bad'] else ''} |" for x in out]
    Path("c2/phase9/control.json").write_text(json.dumps({"verdict": v, "lost": lost, "as_bad": bad, "p": (1 + bad) / 22, "time_keeps": keep, "sets": out}, indent=1))
    Path("c2/phase9/control.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "run", "test", "report"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int)
    ap.add_argument("--hours", type=float, default=1e9)
    a = ap.parse_args()
    {"check": lambda: N.check(a.part), "run": lambda: run(a), "test": lambda: test(a.dir), "report": lambda: report(a.dir)}[a.what]()
