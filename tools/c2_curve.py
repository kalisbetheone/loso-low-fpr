"""ceiling and learning curve on the network itself, early flows to train, late flows to test.

    python -m tools.c2_curve   -> c2/phase9/curve.{md,json}
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

import tools.c2_check as C
import tools.c2_e_run as E
from lono.common import cache_dir, load_exp, load_split
from lono.features import feature_names
from tools.c2_audit2 import low_priority
from tools.c2_confirm_eval import cut, det, mix
from tools.c2_rerun import _test_rows_seeded
from tools.c2_within import NETS

M, DRAWS, OUT = (100, 300, 1000, 3000, 10000), 5, Path("c2/phase9")


def fit(X, y, Z, s):
    return ExtraTreesClassifier(200, n_jobs=1, random_state=s).fit(X, y).predict_proba(Z)[:, 1] if len(np.unique(y)) == 2 else np.zeros(len(Z))


def one(a):
    (net, conf, ph), s = a
    cfg = load_exp(f"configs/{conf}.yaml")
    E.MASKS, n = Path(f"c2/phase{ph}/masks"), len(feature_names(cfg.get("include_ttl", False)))
    nm = lambda sp: np.array(json.loads((cache_dir(cfg) / f"{net}_{sp}_a.json").read_text()))  # noqa: E731
    P, ids = [], np.load(E.MASKS / f"{net}.npz")
    for sp in ("dev_fit", "dev_eval"):
        X, y, t = C._load(cfg, net, sp, n)
        P.append((X, y, t.astype(float), nm(sp)[load_split(cfg, net, sp, with_x=False)["a"]], ids[sp]))
    X, y, t, at, v = (np.concatenate(q) for q in zip(*P))
    k = np.sort(np.unique(v.astype(np.int64) * 2 + y, return_index=True)[1])  # one row per vector and label over both parts
    d = {"X": X[k], "y": y[k].astype(int), "t": t[k], "a": at[k]}
    base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net)
    Z, z, tz = C._load(cfg, net, "test", n, base)
    r = E.protocol_rows(net, "test", z, tz, "P2", base)
    d.update(yt=z[r].astype(int), tt=tz[r].astype(float), at=nm("test")[load_split(cfg, net, "test", with_x=False)["a"][base][r]])
    Z = Z[r]
    pool, te, how = cut(d, np.arange(len(d["y"])))
    out = {"net": net, "s": s, "split": how, "train": [int((d["y"][pool] == c).sum()) for c in (0, 1)], "test": [int((d["yt"][te] == c).sum()) for c in (0, 1)]}
    if min(out["train"]) < 10 or min(out["test"]) < 100:
        return {**out, "ceiling": None, "curve": {}}
    out["ceiling"] = det(d["yt"][te], fit(d["X"][pool], d["y"][pool], Z[te], s))
    low = pool[mix(d["y"][pool], 0.01, C.SEED + 7)]
    out["curve"] = {}
    for m in M:
        if m > len(low):
            continue
        q = []
        for j in range(DRAWS):
            i = np.random.default_rng([20261228, s, j, m]).choice(low, m, replace=False)
            q.append(det(d["yt"][te], fit(d["X"][i], d["y"][i], Z[te], j)))
        out["curve"][m] = q
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(4, initializer=low_priority) as ex:
        R = list(ex.map(one, [(a, s) for a in NETS if a[0] != "hikari" for s in range(3)]))
    (OUT / "curve.json").write_text(json.dumps(R, indent=1))
    md = ["# Own-network ceiling and learning curve, early to late (post hoc)", "", "Detection (%). Curve: median [min, max] of 15 draws, random labels, 1% attacks.", "",
          "| network | split | training flows, benign / attack | ceiling, seeds 0 / 1 / 2 | " + " | ".join(f"{m:,} labels" for m in M) + " |", "|" + "---|" * (4 + len(M))]
    for a in NETS:
        r = [x for x in R if x["net"] == a[0]]
        if r:
            c = [sum((x["curve"].get(m, []) for x in r), []) for m in M]
            md.append(f"| {a[0]} | {r[0]['split']} | {r[0]['train'][0]:,} / {r[0]['train'][1]:,} | " + " / ".join("-" if x["ceiling"] is None else f"{x['ceiling']:.1f}" for x in r) + " | " +
                      " | ".join(f"{np.median(q):.1f} [{min(q):.1f}, {max(q):.1f}]" if q else "-" for q in c) + " |")
    (OUT / "curve.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
