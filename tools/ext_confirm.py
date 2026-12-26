"""Data for the analysis plan: networks never used before, mapped to the 39 features of tools/ext_prepare.py.

    LONO_EXP=configs/confirm.yaml python -m tools.ext_confirm --net cupid     -> data/ext-data/_npy, c2/phase9/masks, c2/phase9/admit_<net>.json

Cleaning, subsets, caps and deduplication (P2) are those of the earlier networks; the inclusion rule is applied after them.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import tools.c2_check as C
import tools.c2_e_run as E
import tools.ext_prepare as P
from lono.common import load_exp
from lono.features import port_class
from tools.c2_rerun import _test_rows_seeded

OUT = Path("c2/phase9")
# file, column style of ext_prepare.MAP (0 newer CICFlowMeter, 1 older)
SRC = {"cupid": ("cupid/CUPID-Auto-Labeled.csv", 0), "rosids": ("rosids23/ROSIDS23.csv", 1),
       "lspr6": ("lspr23/ipv6.parquet", None)}  # IPv6 TCP and UDP flows of LSPR23: only these have payload lengths without headers
LSPR = {"fwd_pkts": "Tot Fwd Pkts", "bwd_pkts": "Tot Bwd Pkts", "iat_std": "Flow IAT Stddev", "fwd_iat_tot": "Fwd IAT Tot", "bwd_iat_tot": "Bwd IAT Tot"}


def when(s):
    """ISO or day-first times, in ms."""
    s = s.astype(str)
    iso = s.str.match(r"\d{4}-")
    t = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    t[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d %H:%M:%S")
    t[~iso] = pd.to_datetime(s[~iso], format="%d/%m/%Y %I:%M:%S %p")
    assert t.notna().all()
    return (t - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)


def read(net, src, nrows=None):
    f, col = SRC[net]
    if net == "lspr6":
        cols = {k: LSPR.get(k, m[0]) for k, m in P.MAP.items()}
        d = pd.read_parquet(Path(src) / f, columns=[*cols.values(), "SrcPort", "DstPort", "Protocol", "Label", "mTimestampStart"])
        d = d[d["Protocol"].isin(["6", "17"])]
        r = pd.DataFrame({k: pd.to_numeric(d[c], errors="coerce").to_numpy(np.float64) for k, c in cols.items()})
        r["src_port_class"], r["dst_port_class"] = (port_class(pd.to_numeric(d[c]).to_numpy()) for c in ("SrcPort", "DstPort"))
        r["y"], r["t"] = (d["Label"] == "1").astype(int).to_numpy(), pd.to_numeric(d["mTimestampStart"]).to_numpy() // 1000
        r["attack"] = np.where(r.y == 1, "Attack", "BENIGN")
        return r
    want = [m[col] for m in P.MAP.values()] + ["Src Port", "Dst Port", "Label", "Timestamp"]
    d = pd.read_csv(Path(src) / f, usecols=lambda c: c.strip() in want, low_memory=False, nrows=nrows)
    d.columns = [c.strip() for c in d.columns]
    assert set(want) == set(d.columns), set(want) ^ set(d.columns)
    r = pd.DataFrame({k: pd.to_numeric(d[m[col]], errors="coerce").to_numpy(np.float64) for k, m in P.MAP.items()})
    r["src_port_class"], r["dst_port_class"] = port_class(d["Src Port"].to_numpy()), port_class(d["Dst Port"].to_numpy())
    a = d["Label"].astype(str).str.strip().replace({"0": "BENIGN", "1": "Attack", "Benign": "BENIGN"})
    r["attack"], r["y"], r["t"] = a, (a != "BENIGN").astype(int), when(d["Timestamp"])
    return r


def admit(net):
    """Rows left after deduplication; the rule needs 5,000 benign and 1,000 attack flows in the test part, in every seed."""
    cfg, n = load_exp(), []
    for s in range(3):
        base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net)
        _, y, t = C._load(cfg, net, "test", 39, base)
        y = y[E.protocol_rows(net, "test", y, t, "P2", base)]
        n.append([int((y == 0).sum()), int((y == 1).sum())])
    r = {"net": net, "test_benign_attack_by_seed": n, "admitted": all(b >= 5000 and a >= 1000 for b, a in n)}
    for sp in ("dev_fit", "dev_eval"):
        _, y, t = C._load(cfg, net, sp, 39)
        k = y[E.protocol_rows(net, sp, y, t, "P2")]
        r[sp] = {"rows": len(y), "attack": int(y.sum()), "after_dedup": len(k), "attack_after": int(k.sum())}
    (OUT / f"admit_{net}.json").write_text(json.dumps(r, indent=1))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=list(SRC), required=True)
    a = ap.parse_args()
    P.read = read
    P.build(a.net, "data/ext", "data/ext-data")
    print("mask", E.make_mask(a.net))
    print(json.dumps(admit(a.net)))
