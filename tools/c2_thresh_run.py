"""refit the 200 configurations on all sources and measure FPR and TPR on the target with thresholds set on the sources.

    python -m tools.c2_thresh_run pack <out dir>                      (needs the datasets; writes thresh-pkg.zip)
    python -m tools.c2_thresh_run check | run --part K --out <dir>    (needs ./thresh_pkg only; K = 0, 1; resumes)
Fits are (seed, key, training networks, configuration). key = an older target (sources: the other networks of its family), "new" (the four
CICFlowMeter-style networks are the sources of the three new targets), or "held-<target>-<source>" (one source held out, only for the ten
configurations that LOSO chose for that target and seed). All fits of one configuration run on one machine, all LR and MLP on the same one.
Each fit gives one row in part<K>.jsonl; test scores of the chosen configurations and benign scores of held-out sources go to scores/*.npz.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402

PKG, P10 = Path("thresh_pkg"), Path("c2/phase10")
NF, EXT, NEW = ("unsw", "ton", "bot", "cic18"), ("cic17", "hikari", "insdn", "usb"), ("cupid", "rosids", "lspr6")
OLD, ALPHA, D = ("cic17", "insdn", "usb", "hikari", "unsw", "ton"), (0.001, 0.01), {}
CHECK = [(0, "cic17", "lgbm05"), (0, "insdn", "lgbm18"), (0, "hikari", "et12"), (0, "new", "rf10"), (0, "unsw", "rf06")]


def part(net, split, s=0):
    """Unique flows of one subset: features, labels, vector ids and how often each (vector, label) occurs in the subset as distributed."""
    import tools.c2_e_run as E
    from lono.common import load_exp
    from lono.features import feature_names
    from tools.c2_rerun import _test_rows_seeded
    conf, ph = ("experiment", 5) if net in NF else ("external", 6) if net in EXT else ("confirm", 9)
    cfg = load_exp(f"configs/{conf}.yaml")
    n, E.MASKS = len(feature_names(cfg.get("include_ttl", False))), Path(f"c2/phase{ph}/masks")
    base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net) if split == "test" else None
    X, y, t = C._load(cfg, net, split, n, base)
    r = E.protocol_rows(net, split, y, t, "P2", base)
    ids = np.load(E.MASKS / f"{net}.npz")[split]
    k = (ids if base is None else ids[base]).astype(np.int64) * 2 + y
    u, c = np.unique(k, return_counts=True)
    return X[r], y[r].astype(int), k[r] // 2, c[np.searchsorted(u, k[r])]


def threshold(parts, a):
    """Smallest observed benign score at which the mean over the sources of their false-positive rates (score > threshold) is at most a."""
    s = np.concatenate(parts)
    w = np.concatenate([np.full(len(p), 1 / (len(parts) * len(p))) for p in parts])
    o = np.argsort(-s, kind="stable")
    s, above = s[o], np.r_[0, np.cumsum(w[o])]
    first = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])  # above[first] = share of benign flows with a higher score
    return s[first[np.flatnonzero(above[first] <= a + 1e-12)[-1]]]


def rates(t, s, y, n):
    """FPR and TPR on unique flows, then weighted by how often each flow occurs."""
    hit = s > t
    return [float(np.average(hit[y == c], weights=w)) for w in (None, n) for c, w in ((0, None if w is None else w[y == 0]), (1, None if w is None else w[y == 1]))]


def get(name):
    """Arrays of one packed subset; test subsets of another seed are dropped."""
    if name not in D:
        if name.startswith("test"):
            for k in [k for k in D if k.startswith("test") and k[:5] != name[:5]]:
                del D[k]
        with np.load(PKG / f"{name}.npz") as z:
            D[name] = {k: z[k] for k in z.files}
    return D[name]


def fresh(net, train):
    """dev_eval flows of a network whose vector is not in the training data."""
    d = get(f"dev_{net}")
    return ~d["seen"][:, [(NF if net in NF else EXT).index(m) for m in train]].any(1)


def fit(s, key, train, c):
    """Row of results and the arrays to keep."""
    c = dict(c)
    if c["family"] != "lr":
        c["seed"] += 1000 * s
    model, needs = C.build(c)
    X, y, sc = np.vstack([get(f"fit_{n}")["X"] for n in train]), np.concatenate([get(f"fit_{n}")["y"] for n in train]), None
    if needs:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, sc)
    model.fit(X, y)
    score = lambda Z: model.predict_proba(C._prep(Z, sc) if sc is not None else Z)[:, 1].astype(np.float32)  # noqa: E731
    top, r, keep = json.loads((PKG / "top.json").read_text()), {"s": s, "key": key, "cfg": c["id"]}, {}
    held = [key.split("-")[2]] if key.startswith("held-") else [key] if key in EXT and c["id"] in top[f"new|{s}"] else []
    for n in held:
        d = get(f"dev_{n}")
        keep[f"held/{n}"] = score(d["X"][fresh(n, train) & (d["y"] == 0)])
    if key.startswith("held-"):
        return r, keep
    q, ys, ok = [score(get(f"dev_{n}")["X"]) for n in train], [get(f"dev_{n}")["y"] for n in train], [fresh(n, train) for n in train]
    a, b, k = np.concatenate(q).astype(float), np.concatenate(ys), np.concatenate(ok)
    r["pooled"] = [C.pauc(b, a), C.pauc(b[k], a[k])]
    t = [threshold([v[o & (z == 0)] for v, z, o in zip(q, ys, ok)], al) for al in ALPHA]
    r["threshold"] = [float(v) for v in t]
    for n in NEW if key == "new" else (key,):
        d = get(f"test{s}_{n}")
        z = score(d["X"])
        r[n] = {"pauc": C.pauc(d["y"], z.astype(float)), "seen": [rates(v, z, d["y"], d["n"]) for v in t], "target": [rates(threshold([z[d["y"] == 0]], al), z, d["y"], d["n"]) for al in ALPHA]}
        if c["id"] in top[f"{key}|{s}"]:
            keep[n] = z
    return r, keep


def job(s, key, train, c, out):
    r, keep = fit(s, key, train, c)
    if keep:
        p = Path(out) / "scores" / f"{s}_{key}_{c['id']}.npz"
        np.savez_compressed(p.with_suffix(".tmp.npz"), **keep)
        os.replace(p.with_suffix(".tmp.npz"), p)
    return r


def jobs(top):
    cf = C.configs()
    out = []
    for s in range(3):
        for T in OLD:
            S = tuple(n for n in (NF if T in NF else EXT) if n != T)
            out += [(s, T, S, c) for c in cf] + [(s, f"held-{T}-{v}", tuple(n for n in S if n != v), c) for v in S for c in cf if c["id"] in top[f"{T}|{s}"]]
        out += [(s, "new", EXT, c) for c in cf]
    return out


def machine(c):
    """0: LR, MLP and two fifths of each tree family; 1: the other tree models. About equal in time."""
    return 0 if c["family"] in ("lr", "mlp") else (0, 1, 1, 0, 1)[c["seed"] % 5]


def run(a):
    out = Path(a.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    f, top = out / f"part{a.part}.jsonl", json.loads((PKG / "top.json").read_text())
    done = {(r["s"], r["key"], r["cfg"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    J = [j for j in jobs(top) if machine(j[3]) == a.part]
    todo = [j for j in J if (j[0], j[1], j[3]["id"]) not in done]
    todo = sorted([todo[i] for i in np.random.default_rng(1).permutation(len(todo))], key=lambda j: j[0])[:a.limit]
    print(f"part {a.part}: {len(todo)} runs to do, {len(done)} done", flush=True)
    t0, buf = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, q in enumerate(as_completed([ex.submit(job, *j, a.out) for j in todo]), 1):
            buf.append(json.dumps(q.result()) + "\n")
            late = time.time() - t0 > 3600 * a.hours
            if k % 40 == 0 or k == len(todo) or late:
                with open(f, "a", encoding="utf-8") as fh:
                    fh.write("".join(buf))
                buf, e = [], time.time() - t0
                print(f"{k}/{len(todo)}  {e / 60:.0f} min, ETA {e / k * (len(todo) - k) / 60:.0f} min", flush=True)
            if late and k < len(todo):
                ex.shutdown(wait=True, cancel_futures=True)
                print("OUT OF TIME, NOT DONE: run again to continue")
                raise SystemExit(3)
    print("DONE")


def check():
    """Tree models must give the rows of the first machine."""
    ref, worst, cf = json.loads((PKG / "ref.json").read_text()), 0.0, {c["id"]: c for c in C.configs()}
    flat = lambda r: np.hstack([np.ravel(v) if not isinstance(v, dict) else np.hstack([np.ravel(w) for w in v.values()]) for k, v in sorted(r.items()) if k not in ("s", "key", "cfg")])  # noqa: E731
    for s, key, i in CHECK:
        a, b = flat(fit(s, key, train_of(key), cf[i])[0]), flat(ref[f"{s}|{key}|{i}"])
        d = float(np.abs(a - b).max())
        print(s, key, i, f"largest difference {d:.1e} ({len(a)} values)", flush=True)
        worst = max(worst, d)
    print("CHECK OK" if worst <= 1e-6 else "DIFFERENT")
    sys.exit(worst > 1e-6)


def train_of(key):
    return EXT if key == "new" else tuple(n for n in (NF if key in NF else EXT) if n != key)


def pack(out):
    from tools.c2_overlap import hashed
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    PKG.mkdir(exist_ok=True)
    H = {}
    for n in (*NF, *EXT):
        X, y, _, _ = part(n, "dev_fit")
        H[n] = hashed(X)
        np.savez(PKG / f"fit_{n}.npz", X=X, y=y.astype(np.int8))
    for fam in (NF, EXT):
        for n in fam:
            X, y, _, _ = part(n, "dev_eval")
            np.savez(PKG / f"dev_{n}.npz", X=X, y=y.astype(np.int8), seen=np.array([np.isin(hashed(X), H[m]) for m in fam]).T)
    for n in (*OLD, *NEW):
        for s in range(3):
            X, y, _, c = part(n, "test", s)
            np.savez(PKG / f"test{s}_{n}.npz", X=X, y=y.astype(np.int8), n=c.astype(np.int32))
    ids = [c["id"] for c in C.configs()]
    with np.load("c2/phase9/pool_input.npz") as z:
        first = lambda T, s: [ids[i] for i in np.argsort(-z[f"L/{T}/whole"][s], kind="stable")[:10]]  # noqa: E731
        assert all(first(T, s) == first("cupid", s) for T in NEW for s in range(3))
        top = {f"{T}|{s}": first("cupid" if T == "new" else T, s) for T in (*OLD, "new") for s in range(3)}
    (PKG / "top.json").write_text(json.dumps(top))
    cf = {c["id"]: c for c in C.configs()}
    (PKG / "ref.json").write_text(json.dumps({f"{s}|{k}|{i}": fit(s, k, train_of(k), cf[i])[0] for s, k, i in CHECK}))
    with zipfile.ZipFile(out / "thresh-pkg.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(PKG.iterdir()):
            z.write(f, f"thresh_pkg/{f.name}")
        for f in [*Path("lono").glob("*.py"), Path("tools/c2_check.py"), Path("tools/c2_thresh_run.py"), *Path("configs").glob("e*.yaml"), Path("configs/confirm.yaml")]:
            z.write(f, f.as_posix())
    n = [sum(machine(j[3]) == k for j in jobs(top)) for k in range(2)]
    print("packed", round((out / "thresh-pkg.zip").stat().st_size / 1e6, 1), "MB,", n, "fits per part")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pack", "check", "run"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int)
    ap.add_argument("--hours", type=float, default=1e9)
    a = ap.parse_args()
    {"pack": lambda: pack(a.dir), "check": check, "run": lambda: run(a)}[a.what]()
