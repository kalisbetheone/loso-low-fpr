"""every model is fitted once and scored twice, on all test flows and without those whose vector it could have been trained on.

    LONO_EXP=configs/confirm.yaml python -m tools.c2_overlap redo   -> c2/phase10/overlap_redo.json
Reference model of c2_within, learning curve of c2_curve, pre-specified label test of c2_confirm_eval; draws and seeds as in the first runs.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tools.c2_check as C
import tools.c2_confirm_eval as V
import tools.c2_curve as Q
import tools.c2_e_run as E
from lono.common import cache_dir, load_exp, load_split
from lono.features import feature_names
from tools.c2_audit2 import low_priority
from tools.c2_label_train import choose, fit
from tools.c2_overlap import hashed
from tools.c2_rerun import _test_rows_seeded
from tools.c2_thresh_run import NEW, P10
from tools.c2_within import NETS


def both(y, q, seen):
    """Detection on all test flows and without the shared ones."""
    return [V.det(y, q), V.det(y[~seen], q[~seen])]


def network(a):
    """Reference model (whole dev_fit) and learning curve (early to late) of one network and seed."""
    (net, conf, ph), s = a
    cfg = load_exp(f"configs/{conf}.yaml")
    E.MASKS, n = Path(f"c2/phase{ph}/masks"), len(feature_names(cfg.get("include_ttl", False)))
    nm = lambda sp: np.array(json.loads((cache_dir(cfg) / f"{net}_{sp}_a.json").read_text()))  # noqa: E731
    P, ids = [], np.load(E.MASKS / f"{net}.npz")
    for sp in ("dev_fit", "dev_eval"):
        X, y, t = C._load(cfg, net, sp, n)
        P.append((X, y, t.astype(float), nm(sp)[load_split(cfg, net, sp, with_x=False)["a"]], ids[sp].astype(np.int64)))
    base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net)
    Z, z, tz = C._load(cfg, net, "test", n, base)
    r = E.protocol_rows(net, "test", z, tz, "P2", base)
    Z, yt, vt = Z[r], z[r].astype(int), ids["test"][base][r]
    X, y, t = P[0][:3]
    k = E.protocol_rows(net, "dev_fit", y, t, "P2")
    seen = np.isin(vt, ids["dev_fit"])
    out = {"net": net, "s": s, "shared": [int(seen[yt == c].sum()) for c in (0, 1)], "reference": both(yt, Q.fit(X[k], y[k], Z, s), seen)}
    if net == "hikari":
        return out
    X, y, t, at, v = (np.concatenate(q) for q in zip(*P))
    k = np.sort(np.unique(v * 2 + y, return_index=True)[1])
    d = {"X": X[k], "y": y[k].astype(int), "t": t[k], "a": at[k], "yt": yt, "tt": tz[r].astype(float), "at": nm("test")[load_split(cfg, net, "test", with_x=False)["a"][base][r]]}
    v = v[k]
    pool, te, _ = Q.cut(d, np.arange(len(d["y"])))
    if min((d["y"][pool] == c).sum() for c in (0, 1)) < 10 or min((yt[te] == c).sum() for c in (0, 1)) < 100:
        return out
    ye, Ze, seen = yt[te], Z[te], np.isin(vt[te], v[pool])
    out["late"] = both(ye, Q.fit(d["X"][pool], d["y"][pool], Ze, s), seen)
    low, out["curve"] = pool[Q.mix(d["y"][pool], 0.01, C.SEED + 7)], {}
    seen = np.isin(vt[te], v[low])
    for m in Q.M:
        if m <= len(low):
            out["curve"][m] = []
            for j in range(Q.DRAWS):
                i = np.random.default_rng([20261228, s, j, m]).choice(low, m, replace=False)
                out["curve"][m].append(both(ye, Q.fit(d["X"][i], d["y"][i], Ze, j), seen))
    return out


def labels(a):
    """c2_confirm_eval.label_job with a second score; the random draws are the same."""
    warnings.filterwarnings("ignore")
    net, s, rep = a
    d, out = V.data(net, s, Path("c2/phase9/runs")), []
    if d.get("hash") != (net, s):
        d["h"], d["ht"], d["hash"] = hashed(d["X"]), hashed(d["Xt"]), (net, s)
    top, types, cases = int(np.argsort(-V.frozen("whole", s), kind="stable")[0]), sorted(set(d["a"][d["y"] == 1])), ("main", "noise5", "rare", "newtype")
    for case in cases:
        if case == "newtype" and len(types) < 3:
            continue
        rng = np.random.default_rng([20261226, sum(map(ord, net)), s, rep, cases.index(case)])
        i = V.mix(d["y"], 0.001 if case == "rare" else 0.01, C.SEED + 7)
        if case == "newtype":
            held = set(rng.permutation(types)[:len(types) // 2])
            pool, te = i[~np.isin(d["a"][i], list(held))], (d["yt"] == 0) | np.isin(d["at"], list(held))
        else:
            pool, te, _ = V.cut(d, i)
        te = np.flatnonzero(te)
        b, p = te[d["yt"][te] == 0], te[d["yt"][te] == 1]
        te = np.r_[rng.choice(b, min(60000, len(b)), replace=False), rng.choice(p, min(20000, len(p)), replace=False)]
        ye, Xe, seen = d["yt"][te], d["Xt"][te], np.isin(d["ht"][te], d["h"][pool])
        ref = np.array([both(ye, q[te], seen) for q in d["S"]])
        W = {"X": d["X"], "y": d["y"], "H": np.zeros((1, len(d["y"])), bool)}
        for name, (way, m) in V.MAIN.items():
            j = pool[choose(way, W, pool, m, rng)]
            lab = d["y"][j].copy()
            if case == "noise5":
                f = rng.random(m) < 0.05
                lab[f] = 1 - lab[f]
            q = fit(d["X"][j], lab, rep).predict_proba(Xe)[:, 1] if len(np.unique(lab)) == 2 else np.zeros(len(ye))
            out.append({"net": net, "s": s, "rep": rep, "case": case, "way": name, "shared": [int(seen[ye == c].sum()) for c in (0, 1)], "det": both(ye, q, seen), "loso1": ref[top].tolist(), "best": ref.max(0).tolist()})
    return out


def main():
    with ProcessPoolExecutor(3, initializer=low_priority) as ex:
        a = ex.map(network, [(n, s) for n in NETS for s in range(3)])
        b = ex.map(labels, [(n, s, k) for n in NEW for s in range(3) for k in range(V.DRAWS)], chunksize=5)
        nets = list(a)
        print("networks done", file=sys.stderr, flush=True)
        res = {"networks": nets, "labels": [r for q in b for r in q]}
    old = {(r["net"], r["s"]): r for r in json.loads(Path("c2/phase9/curve.json").read_text())}
    within = json.loads(Path("c2/phase9/within.json").read_text())
    lab = {(r["net"], r["s"], r["rep"], r["case"], r["way"]): r["det"] for r in map(json.loads, Path("c2/phase9/labels.jsonl").read_text().splitlines())}
    d = [abs(r["reference"][0] - within[r["net"]][r["s"]]) for r in nets]
    c = [abs(x[0] - y) for r in nets for m, q in r.get("curve", {}).items() for x, y in zip(q, old[r["net"], r["s"]]["curve"][str(m)])]
    e = [abs(r["det"][0] - lab[r["net"], r["s"], r["rep"], r["case"], r["way"]]) for r in res["labels"]]
    res["largest_difference_from_first_run"] = {"reference": max(d), "curve": max(c), "labels": max(e)}
    (P10 / "overlap_redo.json").write_text(json.dumps(res, indent=1))
    print(res["largest_difference_from_first_run"])
