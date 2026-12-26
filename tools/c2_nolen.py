"""the grid without packet-length and byte-volume features, three seeds, CICFlowMeter-style family.

machine 1: python -m tools.c2_nolen pack <out dir>
machine 2:  python -m tools.c2_nolen check --part S | run --part S --out <dir>        (part = seed)
machine 1: LONO_EXP=configs/confirm.yaml python -m tools.c2_nolen report <dir with seed*.jsonl>
LR and MLP are run with all 39 and with the 25 remaining features on the same machine; tree baselines are the stored runs.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
from tools.c2_phase2 import fast_pauc, tpr_of  # noqa: E402

SRC, NEW, PKG, D = ("cic17", "hikari", "insdn", "usb"), ("cupid", "rosids", "lspr6"), Path("nolen_pkg"), {}
TRAINS = [t for k in (2, 3, 4) for t in itertools.combinations(SRC, k)]
CHECK = [("lgbm00", ("cic17", "hikari", "insdn")), ("et04", ("cic17", "hikari", "usb")), ("rf09", ("hikari", "insdn", "usb")), ("lgbm41", ("hikari", "insdn"))]
DROP = [3, 4, *range(5, 16), 33]  # fwd_bytes, bwd_bytes, the 11 length statistics, bytes_s
DROP_NAMES = ["fwd_bytes", "bwd_bytes", *(f"{d}_len_{q}" for d in ("fwd", "bwd") for q in ("max", "min", "mean", "std")), "len_max", "len_min", "len_mean", "bytes_s"]
KEEP = {True: np.arange(39), False: np.setdiff1d(np.arange(39), DROP)}
OWN = ("lr", "mlp")


def det(y, q):
    return 100 * float(tpr_of(fast_pauc(y, q)))


def job(cid, train, s, full):
    if D.get("s") != s:
        D.clear()
        D["s"] = s
        for p in [*PKG.glob("fit_*.npz"), *PKG.glob("dev_*.npz"), *PKG.glob(f"test{s}_*.npz")]:
            z = np.load(p)
            D[p.stem.replace(f"test{s}_", "test_")] = tuple(z[k] for k in z.files)
    c, keep = dict(next(c for c in C.configs() if c["id"] == cid)), KEEP[full]
    if c["family"] != "lr":
        c["seed"] += 1000 * s
    X, y = np.vstack([D[f"fit_{n}"][0] for n in train])[:, keep], np.concatenate([D[f"fit_{n}"][1] for n in train])
    m, needs = C.build(c)
    sc = None
    if needs:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, sc)
    m.fit(X, y)
    score = lambda Z: m.predict_proba(C._prep(Z[:, keep], sc) if sc is not None else Z[:, keep])[:, 1]  # noqa: E731
    r, out = {"cfg": cid, "train": list(train), "s": s, "full": full, "dev": {}, "blocks": {}, "test": {}}, [n for n in SRC if n not in train]
    for n in out:
        Z, z, b = D[f"dev_{n}"]
        q = score(Z)
        r["dev"][n] = det(z, q)
        r["blocks"][n] = [det(z[b == k], q[b == k]) if 0 < z[b == k].sum() < (b == k).sum() else None for k in range(3)]
    for n in out if len(train) == 3 else NEW if len(train) == 4 else ():
        Z, z = D[f"test_{n}"]
        r["test"][n] = det(z, score(Z))
    return r


def jobs(s):
    a = [(c["id"], t, s, False) for c in C.configs() for t in TRAINS] + [(c["id"], t, s, True) for c in C.configs() if c["family"] in OWN for t in TRAINS]
    return [a[i] for i in np.random.default_rng(3).permutation(len(a))]


def stored(s):
    return {(r["cfg"], tuple(r["train"])): r["res"] for r in map(json.loads, open(f"c2/phase8/ext_s{s}/raw.jsonl"))}


def pack(out):
    import tools.c2_e_run as E
    from lono.common import load_exp, time_blocks
    from tools.c2_rerun import _test_rows_seeded
    from tools.ext_prepare import FEATURES
    assert sorted(FEATURES[i] for i in DROP) == sorted(DROP_NAMES) and len(set(DROP)) == 14
    os.environ["LONO_EXP"] = "configs/confirm.yaml"
    cfg, out, ref = load_exp("configs/confirm.yaml"), Path(out), {}
    out.mkdir(parents=True, exist_ok=True)
    for s in range(3):
        R = stored(s)
        for c, t in CHECK:
            r = R[(c, t)]
            f = lambda v: None if v != v else 100 * float(tpr_of(v))  # noqa: E731
            ref[f"{s}|{c}|{','.join(t)}"] = {"test": {n: f(v) for n, v in r.get("target", {}).items()} if len(t) == 3 else {}, "blocks": {n: [f(v) for v in b] for n, b in r["blocks"].items()}}
    with zipfile.ZipFile(out / "nolen-pkg.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        def put(name, **k):
            with z.open(f"nolen_pkg/{name}.npz", "w") as f:
                np.savez(f, **k)
        for n in (*SRC, *NEW):
            E.MASKS = Path("c2/phase6/masks" if n in SRC else "c2/phase9/masks")
            if n in SRC:
                X, y, t = C._load(cfg, n, "dev_fit", 39)
                k = E.protocol_rows(n, "dev_fit", y, t, "P2")
                put(f"fit_{n}", X=X[k], y=y[k])
                X, y, t = C._load(cfg, n, "dev_eval", 39)
                k = E.protocol_rows(n, "dev_eval", y, t, "P2")
                put(f"dev_{n}", X=X[k], y=y[k], b=time_blocks(t[k], 3))
            for s in range(3):
                b = (_test_rows_seeded(s) if s else C.test_rows)(cfg, n)
                X, y, t = C._load(cfg, n, "test", 39, b)
                k = E.protocol_rows(n, "test", y, t, "P2", b)
                put(f"test{s}_{n}", X=X[k], y=y[k])
        z.writestr("nolen_pkg/ref.json", json.dumps(ref))
        for f in [*Path("lono").glob("*.py"), *(Path("tools") / f"{m}.py" for m in ("c2_check", "c2_phase2", "c2_nolen")), Path("configs/confirm.yaml")]:
            z.write(f, f.as_posix())
    print("packed", round((out / "nolen-pkg.zip").stat().st_size / 1e6, 1), "MB,", len(jobs(0)), "jobs per session")


def check(s):
    ref, worst = json.loads((PKG / "ref.json").read_text()), 0.0
    for c, t in CHECK:
        a, g = ref[f"{s}|{c}|{','.join(t)}"], job(c, t, s, True)
        d = [abs(g["test"][n] - v) for n, v in a["test"].items()]
        for n, b in a["blocks"].items():
            assert [v is None for v in b] == [v is None for v in g["blocks"][n]], "blocks differ"
            d += [abs(u - v) for u, v in zip(b, g["blocks"][n]) if u is not None]
        print(c, "+".join(t), "largest difference from the stored runs:", f"{max(d):.1e}", f"({len(d)} values)", flush=True)
        worst = max(worst, max(d))
    print("CHECK OK" if worst <= 1e-6 else "DIFFERENT")
    sys.exit(worst > 1e-6)


def run(a):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    f = Path(a.out) / f"seed{a.part}.jsonl"
    done = {(r["cfg"], tuple(r["train"]), r["s"], r["full"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    todo = [j for j in jobs(a.part) if j not in done][:a.limit]
    print(f"seed {a.part}: {len(todo)} runs to do, {len(done)} done", flush=True)
    t0, buf = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, q in enumerate(as_completed([ex.submit(job, *j) for j in todo]), 1):
            buf.append(json.dumps(q.result()) + "\n")
            if k % 40 == 0 or k == len(todo):
                with open(f, "a", encoding="utf-8") as fh:
                    fh.write("".join(buf))
                buf, e = [], time.time() - t0
                print(f"{k}/{len(todo)}  {e / 60:.0f} min, left ~{e / k * (len(todo) - k) / 60:.0f} min", flush=True)
    print("DONE")


def report(src, out):
    from scipy.stats import spearmanr

    from tools.c2_n123 import FAM
    from tools.c2_n5_report import IDS
    from tools.c2_pool import HOW, POOL, averages, run as pool_run
    R = {(r["cfg"], tuple(r["train"]), r["s"], r["full"]): r for f in sorted(Path(src).rglob("seed*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}
    miss = [j for s in range(3) for j in jobs(s) if j not in R]
    if miss:
        raise SystemExit(f"incomplete: {len(miss)} missing, e.g. {miss[:3]}")
    z = np.load("c2/phase9/pool_input.npz")
    own, num = np.isin(FAM, OWN), lambda b: np.array([np.nan if v is None else v for v in b], float)
    base_t = {k[2:]: z[k] for k in z.files if k.startswith("t/")}

    def side(full):
        t, L = {T: v.copy() for T, v in base_t.items()}, {T: {h: z[f"L/{T}/{h}"].copy() for h in HOW} for T in base_t}
        for T in (*SRC, *NEW):
            S = [n for n in SRC if n != T]
            for s in range(3):
                old = stored(s) if full else None
                def dev(i, k, n):  # whole-network score and blocks of source n, trained on the other sources
                    tr = tuple(m for m in S if m != n)
                    if not full or own[k]:
                        r = R[(i, tr, s, full)]
                        return r["dev"][n], num(r["blocks"][n])
                    q = old[(i, tr)]
                    v = np.array(list(q["dev"][n].values()), float)
                    return 100 * float(v[:, 0] @ v[:, 3] / v[:, 0].sum()), np.array([100 * float(tpr_of(b)) if b == b else np.nan for b in q["blocks"][n]])
                E = [[dev(i, k, n) for n in S] for k, i in enumerate(IDS)]
                L[T]["whole"][s] = np.round([np.mean([e[0] for e in r]) for r in E], 9)
                L[T]["blocks"][s] = np.round([np.nanmean(np.concatenate([e[1] for e in r])) for r in E], 9)
                net = np.round([[np.nanmean(e[1]) for e in r] for r in E], 9)
                L[T]["rank"][s], L[T]["z"][s] = averages(net)
                L[T]["wrank"][s], L[T]["wz"][s] = averages(np.round([[e[0] for e in r] for r in E], 9))
                for k, i in enumerate(IDS):
                    if not full or own[k]:
                        t[T][s][k] = R[(i, tuple(S), s, full)]["test"][T]
            t[T] = np.round(t[T], 9)
        return t, L

    A, inp = {w: side(full) for w, full in (("with", True), ("without", False))}, {}
    for w, (t, L) in A.items():
        inp |= {f"{w}/t/{T}": v for T, v in t.items()} | {f"{w}/L/{T}/{h}": v for T, d in L.items() for h, v in d.items()}
    with ProcessPoolExecutor(2) as ex:  # each version has its own generator, so the order does not matter
        runs = dict(zip(A, ex.map(pool_run, *zip(*[(t, L, np.arange(200), np.random.default_rng(20261231)) for t, L in A.values()]))))
    res = {w: {T: {**runs[w][T], "rho": {h: [float(spearmanr(L[T][h][s], t[T][s])[0]) for s in range(3)] for h in HOW}, "seed_mean": t[T].mean(1).tolist(), "best": float(t[T].max(1).mean())} for T in (*SRC, *NEW)} for w, (t, L) in A.items()}
    cells = [f"{h}/{p}/10" for h in ("blocks", "whole", "rank", "z") for p in POOL]  # the plan's eight averages; the rule reads only these
    more = [f"{h}/{p}/10" for h in ("wrank", "wz") for p in POOL]
    lift = {w: {T: float(np.mean([x["cells"][c]["det"] for c in cells]) - x["mean"]) for T, x in r.items()} for w, r in res.items()}
    n = {w: {T: [sum(x["cells"][c]["holm"] < .05 and (x["cells"][c]["det"] > x["mean"]) == up for c in cells) for up in (True, False)] for T, x in r.items()} for w, r in res.items()}
    lift12 = {w: {T: float(np.mean([x["cells"][c]["det"] for c in cells + more]) - x["mean"]) for T, x in r.items()} for w, r in res.items()}
    a, b, k = lift["without"]["cic17"], lift["with"]["cic17"], n["without"]["cic17"][0]
    v = "NO CONCLUSION (mean below 2%)" if min(res["without"]["cic17"]["seed_mean"]) < 2 else "REMAINS" if k >= 5 and a >= b / 2 else "GONE" if k <= 1 and a < b / 2 else "WEAKER / UNCLEAR"
    md = ["# Without packet-length and byte-volume features (the analysis plan, post hoc)", "", f"**CIC-IDS2017: {v}** (better in {k}/8 averages; advantage {a:.1f} points, {b:.1f} with all features)", "",
          "Detection (%), ten configurations, mean of three seeds: chosen in each seed / chosen once. Bold: Holm p < 0.05.", "",
          "| network | features | mean of 200 [95% of random tens] | best | " + " | ".join(HOW) + " | better, worse (of 8) | advantage |", "|" + "---|" * (6 + len(HOW))]
    for T in (*SRC, *NEW):
        for w in res:
            x = res[w][T]
            c = [" / ".join(("**{:.1f}**" if x["cells"][f"{h}/{p}/10"]["holm"] < .05 else "{:.1f}").format(x["cells"][f"{h}/{p}/10"]["det"]) for p in POOL) for h in HOW]
            md.append(f"| {T} | {'39' if w == 'with' else '25'} | {x['mean']:.1f} [{x['null95'][0]:.1f}, {x['null95'][1]:.1f}] | {x['best']:.1f} | " + " | ".join(c) + f" | {n[w][T][0]}, {n[w][T][1]} | {lift[w][T]:+.1f} |")
    out = Path(out)
    np.savez_compressed(out / "nolen_input.npz", **inp)
    (out / "nolen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "nolen.json").write_text(json.dumps({"verdict": v, "lift": lift, "lift12": lift12, "counts": n, "res": res}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pack", "check", "run", "report"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--out", default="c2/phase9")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"pack": lambda: pack(a.dir), "check": lambda: check(a.part), "run": lambda: run(a), "report": lambda: report(a.dir, a.out)}[a.what]()
