"""feature vectors shared by the subsets, and the own-network results without the shared flows.

    python -m tools.c2_overlap          -> c2/phase10/overlap.json   (shares, about half a minute)
    python -m tools.c2_overlap redo     -> c2/phase10/overlap_redo.json   (reference model, learning curve, label test without shared test flows)
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tools.c2_check as C
import tools.c2_e_run as E
from lono.common import load_exp
from lono.features import feature_names
from tools.c2_audit2 import low_priority
from tools.c2_rerun import _test_rows_seeded
from tools.c2_thresh_run import EXT, NEW, NF, OLD, P10

MULT = np.random.default_rng(0).integers(1, 2**63, size=64, dtype=np.uint64) | np.uint64(1)


def hashed(X):
    """64-bit hash of every feature vector, comparable between networks (equal vectors only; -0.0 = 0.0)."""
    v = np.ascontiguousarray(X.astype(np.float32) + np.float32(0)).view(np.uint32).astype(np.uint64)
    h = np.zeros(len(v), np.uint64)
    for j in range(v.shape[1]):
        h = (h ^ (v[:, j] * MULT[j])) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
    return h


def load(net):
    """All flows of the three subsets as distributed: hash, label, start time, and which rows are kept as unique flows."""
    conf, ph = ("experiment", 5) if net in NF else ("external", 6) if net in EXT else ("confirm", 9)
    cfg, d = load_exp(f"configs/{conf}.yaml"), {}
    n, E.MASKS = len(feature_names(cfg.get("include_ttl", False))), Path(f"c2/phase{ph}/masks")
    for sp, s in [("dev_fit", 0), ("dev_eval", 0)] + ([("test", s) for s in range(3)] if net not in ("bot", "cic18") else []):
        base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net) if sp == "test" else None
        X, y, t = C._load(cfg, net, sp, n, base)
        k = np.zeros(len(y), bool)
        k[E.protocol_rows(net, sp, y, t, "P2", base)] = True
        h = hashed(X)
        ids = np.load(E.MASKS / f"{net}.npz")[sp]
        assert len(np.unique(h)) == len(np.unique(ids if base is None else ids[base])), "hash collision"
        d[sp, s] = {"h": h, "y": y.astype(int), "t": np.asarray(t).astype(np.int64), "u": k}
    return net, d


def share(q, ref, unique):
    """Share (%) of benign and attack flows of q whose vector is in ref with the same label, and only with the other label."""
    k = q["u"] if unique else np.ones(len(q["y"]), bool)
    out = {}
    for c, name in enumerate(("benign", "attack")):
        h = q["h"][k & (q["y"] == c)]
        a, b = (np.isin(h, np.concatenate([r["h"][r["y"] == z] for r in ref])) for z in (c, 1 - c))
        out[name] = [100 * float(a.mean()), 100 * float((b & ~a).mean())]
    return out


def shares():
    nets = [*OLD, *NEW, "bot", "cic18"]
    with ProcessPoolExecutor(4, initializer=low_priority) as ex:
        D = dict(ex.map(load, nets))
    res = {}
    for n in nets:
        fam = NF if n in NF else EXT
        src, own = [D[m]["dev_fit", 0] for m in fam if m != n], [D[n]["dev_fit", 0]]
        r = res[n] = {}
        for u, name in ((False, "as_distributed"), (True, "unique")):
            q = r[name] = {"eval_own": share(D[n]["dev_eval", 0], own, u)}
            if n not in NEW:
                q["eval_others"] = share(D[n]["dev_eval", 0], src, u)
            if ("test", 0) in D[n]:
                q["test_sources"] = [share(D[n]["test", s], src, u) for s in range(3)]
                q["test_own"] = [share(D[n]["test", s], own, u) for s in range(3)]
        if ("test", 0) in D[n] and n != "hikari":  # same vector: also the same start time as a copy in dev_fit?
            f = own[0]
            pairs = np.unique(np.rec.fromarrays([f["h"], f["t"]], names="h,t"))
            r["same_time"] = []
            for s in range(3):
                q = D[n]["test", s]
                k = q["u"] & np.isin(q["h"], f["h"])
                same = np.isin(np.rec.fromarrays([q["h"][k], q["t"][k]], names="h,t"), pairs)
                r["same_time"].append({"shared": int(k.sum()), "same_time": int(same.sum()), "unique_test": int(q["u"].sum())})
            r["time_step"] = int(np.gcd.reduce(f["t"][:20000] - f["t"][0])) if len(f["t"]) else 0
    P10.mkdir(exist_ok=True)
    (P10 / "overlap.json").write_text(json.dumps(res, indent=1))
    g = lambda d: "/".join(f"{x:.2f}" for x in [*d["benign"], *d["attack"]])  # noqa: E731
    m = lambda L: {c: np.max([x[c] for x in L], 0) for c in ("benign", "attack")}  # noqa: E731
    print("benign same/other only/attack same/other only; test: largest of three seeds")
    for n, r in res.items():
        for u in ("as_distributed", "unique"):
            q = r[u]
            print(f"{n:7s}{u:15s} eval-own {g(q['eval_own'])}" + (f" | eval-others {g(q['eval_others'])}" if "eval_others" in q else "") + (f" | test-sources {g(m(q['test_sources']))} | test-own {g(m(q['test_own']))}" if "test_own" in q else ""))
        if "same_time" in r:
            print("        same start time:", " ".join(f"{x['same_time']}/{x['shared']} of {x['unique_test']}" for x in r["same_time"]), "time step", r["time_step"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", choices=["shares", "redo"], default="shares")
    if ap.parse_args().what == "shares":
        shares()
    else:
        from tools.c2_overlap_redo import main
        main()
