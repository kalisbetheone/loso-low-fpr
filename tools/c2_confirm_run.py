"""Train the 200 configurations on the four source networks and store scores on the new networks (the analysis plan).

    LONO_EXP=configs/confirm.yaml python -m tools.c2_confirm_run --seed-offset 0 [--nets cupid,rosids] [--workers 5]
Scores go to c2/phase9/runs/s<seed>/<net>/<cfg>.npy (one per test flow, protocol P2) and are not printed: they stay sealed
until the set of new networks is final. Resumes.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
import tools.c2_e_run as E  # noqa: E402
from lono.common import load_exp  # noqa: E402
from tools.c2_audit2 import low_priority  # noqa: E402
from tools.c2_rerun import _test_rows_seeded  # noqa: E402

RUNS, SOURCES, D = Path("c2/phase9/runs"), ["cic17", "hikari", "insdn", "usb"], {}


def test_part(net, s):
    """Test flows of one network: features, labels, times and their rows in the stored test subset."""
    cfg = load_exp()
    base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net)
    X, y, t = C._load(cfg, net, "test", 39, base)
    r = E.protocol_rows(net, "test", y, t, "P2", base)
    return X[r], y[r], t[r], base[r]


def init(s, nets):
    low_priority()
    cfg, tr = load_exp(), []
    src = Path("c2/phase6/masks")
    keep, E.MASKS = E.MASKS, src
    for n in SOURCES:
        X, y, t = C._load(cfg, n, "dev_fit", 39)
        r = E.protocol_rows(n, "dev_fit", y, t, "P2")
        tr.append((X[r], y[r]))
    E.MASKS = keep
    D["X"], D["y"] = np.vstack([a for a, _ in tr]), np.concatenate([b for _, b in tr])
    D["s"], D["test"] = s, {n: test_part(n, s)[0] for n in nets}


def job(c):
    c = dict(c)
    if c["family"] != "lr":
        c["seed"] += 1000 * D["s"]
    model, needs = C.build(c)
    X, sc = D["X"], None
    if needs:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, sc)
    model.fit(X, D["y"])
    for n, Z in D["test"].items():
        q = model.predict_proba(C._prep(Z, sc) if sc is not None else Z)[:, 1].astype(np.float64)
        assert len(q) == len(Z) and np.isfinite(q).all()
        p = RUNS / f"s{D['s']}" / n / f"{c['id']}.npy"
        np.save(p.with_suffix(".tmp.npy"), q)
        os.replace(p.with_suffix(".tmp.npy"), p)
    return c["id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-offset", type=int, required=True)
    ap.add_argument("--nets", default="cupid,rosids")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    nets, s = a.nets.split(","), a.seed_offset
    for n in nets:
        (RUNS / f"s{s}" / n).mkdir(parents=True, exist_ok=True)
    jobs = [c for c in C.configs() if not all((RUNS / f"s{s}" / n / f"{c['id']}.npy").exists() for n in nets)]
    jobs.sort(key=lambda c: c["family"] != "rf")  # slowest family first
    print(f"[confirm s{s}] {len(jobs)} to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(s, nets)) as ex:
        for k, f in enumerate(as_completed([ex.submit(job, c) for c in jobs]), 1):
            f.result()
            if k % 20 == 0 or k == len(jobs):
                print(f"[confirm s{s}] {k}/{len(jobs)}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
