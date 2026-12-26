"""C2 phase 3, B2-B4 (analysis plan): re-run the 200-configuration grid with variations.

    B2  python -m tools.c2_rerun --out c2/phase3/b2 --save-src           (same seeds; also stores source scores)
    B3  python -m tools.c2_rerun --out c2/phase3/b3 --drop TCP_WIN_MAX_IN,TCP_WIN_MAX_OUT,SRC_PORT_CLASS,DST_PORT_CLASS
    B4  python -m tools.c2_rerun --out c2/phase3/b4s1 --seed-offset 1     (model seeds +1000*s, new target subsample)

Uses tools.c2_check unchanged for data loading and models; patches are applied inside each worker process.
Resumes from <out>/raw.jsonl.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import tools.c2_check as C
from lono.common import cache_dir, load_exp
from lono.features import feature_names

N_SRC_TEST = 50_000
OPT = {}


def _test_rows_seeded(s):
    def f(cfg, net):
        y = np.load(cache_dir(cfg) / f"{net}_test_y.npy")
        rng = np.random.default_rng(C.SEED + 1 + 1000 * s)
        ben, att = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        ben = rng.choice(ben, min(C.TEST_CAP["benign"], len(ben)), replace=False)
        att = rng.choice(att, min(C.TEST_CAP["attack"], len(att)), replace=False)
        return np.sort(np.concatenate([ben, att]))
    return f


def _src_positions(n_rows, net):
    """Fixed positions (within a network's target subsample) used to score 2-source models on test rows."""
    rng = np.random.default_rng(C.SEED + 77 + sum(map(ord, net)))
    return np.sort(rng.choice(n_rows, min(N_SRC_TEST, n_rows), replace=False))


def init(opt):
    OPT.update(opt)
    if opt["seed_offset"]:
        C.test_rows = _test_rows_seeded(opt["seed_offset"])
    if opt["drop"]:
        names = feature_names(load_exp().get("include_ttl", False))
        keep = np.array([i for i, n in enumerate(names) if n not in set(opt["drop"])])
        orig = C._load

        def _load(cfg, net, split, ncol, rows=None):
            X, y, t = orig(cfg, net, split, ncol, rows)
            return np.ascontiguousarray(X[:, keep]), y, t
        C._load = _load
    C.init_worker()


def job(c, train):
    t0 = time.time()
    D = C.D
    c = dict(c)
    if c["family"] in ("lgbm", "rf", "et", "mlp"):
        c["seed"] = c["seed"] + 1000 * OPT["seed_offset"]
    model, needs_scale = C.build(c)
    X = np.vstack([D[("fit", n)][0] for n in train])
    y = np.concatenate([D[("fit", n)][1] for n in train])
    scaler = None
    if needs_scale:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, scaler)
    model.fit(X, y)

    def score(Xe):
        return model.predict_proba(C._prep(Xe, scaler) if scaler is not None else Xe)[:, 1]

    save = Path(OPT["save_dir"]) if OPT["save_src"] else None
    tag = "-".join(sorted(train))
    out = {"cfg": c["id"], "train": list(train), "res": {}}
    others = [n for n in D["nets"] if n not in train]
    if len(train) == 2:
        for v in others:
            Xe, ye, b = D[("eval", v)]
            s = score(Xe)
            out["res"][f"loso:{v}"] = [C.pauc(ye[b == k], s[b == k]) for k in range(3)]
            out["res"][f"loso_auc:{v}"] = [C.auc(ye[b == k], s[b == k]) for k in range(3)]
            if save:
                np.save(save / f"{c['id']}_{tag}_eval_{v}.npy", s.astype(np.float32))
                Xt, _ = D[("test", v)]
                np.save(save / f"{c['id']}_{tag}_test_{v}.npy",
                        score(Xt[_src_positions(len(Xt), v)]).astype(np.float32))
    else:
        T = others[0]
        Xs = np.vstack([D[("eval", n)][0] for n in train])
        ys = np.concatenate([D[("eval", n)][1] for n in train])
        si = score(Xs)
        out["res"]["iid"] = C.pauc(ys, si)
        out["res"]["iid_auc"] = C.auc(ys, si)
        if save:
            o = 0
            for n in train:
                m = len(D[("eval", n)][1])
                np.save(save / f"{c['id']}_{tag}_eval_{n}.npy", si[o:o + m].astype(np.float32))
                o += m
        Xt, yt = D[("test", T)]
        st = score(Xt)
        out["res"][f"target:{T}"] = C.pauc(yt, st)
        out["res"][f"target_auc:{T}"] = C.auc(yt, st)
        out["importance"] = C.importances(model, c["family"])
    out["seconds"] = time.time() - t0
    return out


def _run(c, train):
    try:
        return job(c, train)
    except Exception as e:
        return {"cfg": c["id"], "train": list(train), "error": repr(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--drop", default="")
    ap.add_argument("--save-src", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sd = out / "scores_src"
    if a.save_src:
        sd.mkdir(exist_ok=True)
    opt = {"seed_offset": a.seed_offset, "drop": [x for x in a.drop.split(",") if x], "save_src": a.save_src,
           "save_dir": str(sd.resolve())}
    (out / "options.json").write_text(json.dumps(opt, indent=1))
    cfg = load_exp()
    nets = list(cfg["networks"])
    cfgs = C.configs()
    if a.limit:
        seen = {}
        cfgs = [c for c in cfgs if seen.setdefault(c["family"], []).append(c) or len(seen[c["family"]]) <= a.limit]
    if a.save_src:
        for n in nets:  # record which target-subsample positions the 2-source models were scored on
            rows_ = (C.test_rows if not a.seed_offset else _test_rows_seeded(a.seed_offset))(cfg, n)
            np.save(sd / f"_srcpos_{n}.npy", _src_positions(len(rows_), n))
    raw = out / "raw.jsonl"
    done = set()
    if raw.exists():
        for ln in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if "error" not in r:
                done.add((r["cfg"], tuple(sorted(r["train"]))))
    trains = [tuple(sorted(p)) for p in itertools.combinations(nets, 2)] + \
             [tuple(sorted(p)) for p in itertools.combinations(nets, 3)]
    jobs = [(c, t) for c in cfgs for t in trains if (c["id"], t) not in done]
    rng = np.random.default_rng(1)
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]
    print(f"[rerun {a.out}] {len(jobs)} jobs ({len(done)} done), {a.workers} workers, options {opt}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init, initargs=(opt,)) as ex, \
            open(raw, "a", encoding="utf-8") as fh:
        futs = [ex.submit(_run, c, t) for c, t in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            if "error" in r:
                print(f"[rerun] ERROR {r['cfg']} {r['train']}: {r['error']}", flush=True)
            if k % 100 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"[rerun {el / 60:5.1f} min] {k}/{len(jobs)} | ETA {el / k * (len(jobs) - k) / 60:.0f} min",
                      flush=True)
    print("[rerun] done", flush=True)


if __name__ == "__main__":
    main()
