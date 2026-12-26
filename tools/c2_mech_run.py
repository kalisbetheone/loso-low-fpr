"""Benign/attack swap runs for the analysis plan (P2 data, seed 0, every second configuration).

    LONO_EXP=configs/external.yaml python -m tools.c2_mech_run --out c2/phase7/e6 --size 3 [--workers 5]
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
import tools.c2_e_run as E  # noqa: E402


def init(opt):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), int(os.environ.get("MECH_PRIORITY", "0x4000"), 0))  # default: below normal
    E.init(opt)


def pa(sb, sa):
    return C.pauc(np.r_[np.zeros(len(sb), np.int8), np.ones(len(sa), np.int8)], np.r_[sb, sa])


def job(c, train):
    t0, D = time.time(), C.D
    model, needs = C.build(c)
    X = np.vstack([D[("dev_fit", n)][0] for n in train])
    y = np.concatenate([D[("dev_fit", n)][1] for n in train])
    sc = None
    if needs:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, sc)
    model.fit(X, y)

    def split(key):
        Xe, ye = D[key][:2]
        s = model.predict_proba(C._prep(Xe, sc) if sc is not None else Xe)[:, 1]
        return s[ye == 0], s[ye == 1]

    out, others = {}, [n for n in D["nets"] if n not in train]
    if len(train) == 2:
        s = {n: split(("dev_eval", n)) for n in others}
        for b in others:
            for a in others:
                out[f"b:{b}|a:{a}"] = pa(s[b][0], s[a][1])
    else:
        T = others[0]
        tb, ta = split(("test", T))
        db, da = split(("dev_eval", T))
        src = {n: split(("dev_eval", n)) for n in train}
        rng = np.random.default_rng(C.SEED + 7)
        k = min(len(da), int(round(len(db) * 0.01 / 0.99)))
        mix = np.r_[db, da[np.sort(rng.choice(len(da), k, replace=False))]]
        out["target"] = pa(tb, ta)
        out["iid"] = pa(np.concatenate([v[0] for v in src.values()]), np.concatenate([v[1] for v in src.values()]))
        out["src_benign"] = [pa(v[0], ta) for v in src.values()]
        out["src_attack"] = [pa(db, v[1]) for v in src.values()]
        out["src_attack_mix"] = [pa(mix, v[1]) for v in src.values()]
        out["T"] = T
    return {"cfg": c["id"], "train": list(train), "res": out, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, required=True, choices=[2, 3])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from lono.common import load_exp
    raw = Path(a.out) / f"raw{a.size}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["cfg"], tuple(r["train"])) for r in map(json.loads, raw.read_text().splitlines())} if raw.exists() else set()
    jobs = [(c, t) for c in C.configs()[::2] for t in E.trainsets(list(load_exp()["networks"])) if len(t) == a.size and (c["id"], t) not in done]
    jobs = [jobs[i] for i in np.random.default_rng(1).permutation(len(jobs))][:a.limit]
    print(f"[mech {raw}] {len(jobs)} jobs ({len(done)} done)", flush=True)
    opt = {"proto": "P2", "grid": "population", "seed_offset": 0, "fixed_target": False}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(opt,)) as ex, open(raw, "a", encoding="utf-8") as fh:
        for k, f in enumerate(as_completed([ex.submit(job, *j) for j in jobs]), 1):
            fh.write(json.dumps(f.result(), default=float) + "\n")
            fh.flush()
            if k % 50 == 0 or k == len(jobs):
                e = time.time() - t0
                print(f"[mech {raw} {e / 60:.1f} min] {k}/{len(jobs)} | ETA {e / k * (len(jobs) - k) / 60:.0f} min", flush=True)
    print(f"[mech {raw}] done", flush=True)


if __name__ == "__main__":
    main()
