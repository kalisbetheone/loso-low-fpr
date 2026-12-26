"""Runs for the analysis plan: refit the grid and keep detection per attack class, per FPR level, on every unseen network.

    LONO_EXP=configs/external.yaml python -m tools.c2_n_run --out c2/phase8/ext_s0 --seed-offset 0 [--time] [--workers 5]
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import base64  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
import tools.c2_e_run as E  # noqa: E402
from lono.common import load_exp, load_split, time_blocks  # noqa: E402
from lono.features import feature_names  # noqa: E402
from tools.c2_classes import NO_TIME, late  # noqa: E402
from tools.c2_rerun import _test_rows_seeded  # noqa: E402

ALPHA = (0.001, 0.005, 0.01, 0.05, 0.1, 1.0)
OPT, D, MIX = {}, {}, {}


def init(opt):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below normal
    OPT.update(opt)
    cfg = load_exp()
    ncol, s = len(feature_names(cfg.get("include_ttl", False))), opt["seed_offset"]
    D["nets"] = list(cfg["networks"])
    for n in D["nets"]:
        lt = late(cfg, n) if opt["time"] and n not in NO_TIME else None
        for split in ("dev_fit", "dev_eval"):
            X, y, t = C._load(cfg, n, split, ncol)
            a = load_split(cfg, n, split, with_x=False)["a"]
            if lt is None:
                r = E.protocol_rows(n, split, y, t, "P2")
            else:
                pos = np.flatnonzero(lt[split] == (split == "dev_eval"))
                ids = np.load(E.MASKS / f"{n}.npz")[split][pos].astype(np.int64)
                r = np.sort(pos[np.unique(ids * 2 + y[pos], return_index=True)[1]])
            D[(split, n)] = (X[r], y[r], a[r], time_blocks(t[r], 3))
        y = D[("dev_eval", n)][1]
        b, p = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        k = min(len(p), int(round(len(b) * 0.01 / 0.99)))
        MIX[n] = np.sort(np.r_[b, np.random.default_rng(C.SEED + 7).choice(p, k, replace=False)])
        if n in E.TARGETS:
            base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, n)
            X, y, t = C._load(cfg, n, "test", ncol, base)
            r = E.protocol_rows(n, "test", y, t, "P2", base)
            D[("test", n)] = (X[r], y[r], load_split(cfg, n, "test", with_x=False)["a"][base][r])


def detect(sb, sa):
    """Per attack flow, its share of the FPR range [0, alpha] in which it is detected (ties as in the trapezoid rule)."""
    sb = np.sort(sb)
    n = len(sb)
    f0, f1 = 1 - np.searchsorted(sb, sa, side="right") / n, 1 - np.searchsorted(sb, sa, side="left") / n
    w = np.maximum(f1 - f0, 1e-300)
    out = []
    for a in ALPHA:
        x = np.clip(a - f0, 0, None)
        out.append(np.where(a >= f1, a - (f0 + f1) / 2, x * x / (2 * w)) / a)
    return np.array(out)


def by_class(y, a, s):
    d, k = detect(s[y == 0], s[y == 1]), a[y == 1]
    return {int(c): [int((k == c).sum()), *d[:, k == c].mean(1).tolist()] for c in np.unique(k)}


def job(c, train):
    t0, c = time.time(), dict(c)
    if c["family"] != "lr":
        c["seed"] += 1000 * OPT["seed_offset"]
    model, needs = C.build(c)
    X = np.vstack([D[("dev_fit", n)][0] for n in train])
    y = np.concatenate([D[("dev_fit", n)][1] for n in train])
    sc = None
    if needs:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, sc)
    model.fit(X, y)
    score = lambda Z: model.predict_proba(C._prep(Z, sc) if sc is not None else Z)[:, 1]  # noqa: E731
    res = {"dev": {}, "test": {}, "blocks": {}}
    for n in (n for n in D["nets"] if n not in train):
        Xe, ye, ae, bl = D[("dev_eval", n)]
        se = score(Xe)
        res["dev"][n] = by_class(ye, ae, se)
        res["blocks"][n] = [C.pauc(ye[bl == k], se[bl == k]) for k in range(3)]
        if ("test", n) in D:
            Xt, yt, at = D[("test", n)]
            st = score(Xt)
            res["test"][n] = by_class(yt, at, st)
            res.setdefault("target", {})[n] = C.pauc(yt, st)
        if len(train) == 3:
            u = se[MIX[n]]
            conf = np.maximum(u, 1 - u)
            ss = np.concatenate([score(D[("dev_eval", m)][0]) for m in train])
            ys = np.concatenate([D[("dev_eval", m)][1] for m in train])
            err, cs = float(np.mean((ss >= 0.5) != ys)), np.maximum(ss, 1 - ss)
            hot = u > np.sort(u)[::-1][int(0.01 * len(u))]
            res["unlab"] = {"mc": float(conf.mean()), "atc": float(np.mean(conf >= np.quantile(cs, err))), "src_err": err,
                            "lab": base64.b64encode(np.packbits(u >= 0.5)).decode(), "hot": base64.b64encode(np.packbits(hot)).decode(), "n": len(u)}
            res["pooled"] = [float(v) for v in detect(ss[ys == 0], ss[ys == 1]).mean(1)]
    return {"cfg": c["id"], "train": list(train), "res": res, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--families", help="comma-separated; default all")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw, opt = out / "raw.jsonl", {"seed_offset": a.seed_offset, "time": a.time}
    (out / "options.json").write_text(json.dumps(opt))
    done = {(r["cfg"], tuple(r["train"])) for r in map(json.loads, raw.read_text().splitlines())} if raw.exists() else set()
    jobs = [(c, t) for c in C.configs()[::a.every] if not a.families or c["family"] in a.families.split(",") for t in E.trainsets(list(load_exp()["networks"])) if (c["id"], t) not in done]
    jobs = [jobs[i] for i in np.random.default_rng(1).permutation(len(jobs))]
    print(f"[n_run {out.name}] {len(jobs)} jobs ({len(done)} done), {a.workers} workers, {opt}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(opt,)) as ex, open(raw, "a", encoding="utf-8") as fh:
        for k, f in enumerate(as_completed([ex.submit(job, *j) for j in jobs]), 1):
            fh.write(json.dumps(f.result(), default=float) + "\n")
            fh.flush()
            os.fsync(fh.fileno())  # survive a crash of the machine
            if k % 100 == 0 or k == len(jobs):
                e = time.time() - t0
                print(f"[n_run {out.name} {e / 60:.1f} min] {k}/{len(jobs)} | ETA {e / k * (len(jobs) - k) / 60:.0f} min", flush=True)
    print(f"[n_run {out.name}] done", flush=True)


if __name__ == "__main__":
    main()
