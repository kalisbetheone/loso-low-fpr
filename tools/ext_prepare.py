"""E6 data: four networks outside the NF-v3 family, mapped to one CICFlowMeter-style feature set.

    python -m tools.ext_prepare --src data/ext --out data/ext-data [--net insdn]

Sources (downloaded 22 Dec 2026, hashes in data/ext/SHA256.txt):
    cic17   CIC-IDS2017, corrected release (Liu et al., CNS 2022); "Attempted" flows relabelled benign as its authors advise
    hikari  HIKARI-2021 v1.3.5 (zeek-flowmeter; no timestamps, file order is used for time blocks)
    insdn   InSDN (CICFlowMeter)
    usb     USB-IDS-1, REGULAR and the four NoDefense attack files (corrected CICFlowMeter)

Only features with the same meaning in all four are kept (checked on the data before any model was trained):
    - protocol is absent from HIKARI;
    - flag counts and the initial forward window are wrong in InSDN (old CICFlowMeter: ACK count near 0, window 0);
    - its overall packet-length mean is off by about 10%, so the mean is recomputed and the overall std dropped.
Rates are recomputed from counts and duration. Flows with fewer than two packets are removed: CICFlowMeter does not
export them, zeek-flowmeter does.
"""

from __future__ import annotations

import argparse
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from lono.features import port_class

FILES = {"cic17": ("cicids2017/CICIDS2017_improved.zip", ["monday.csv", "tuesday.csv", "wednesday.csv", "thursday.csv", "friday.csv"]),
         "hikari": ("hikari2021/ALLFLOWMETER_HIKARI2021.csv.zip", ["ALLFLOWMETER_HIKARI2021.csv"]),
         "insdn": ("insdn/InSDN_DatasetCSV.zip", ["InSDN_DatasetCSV/Normal_data.csv", "InSDN_DatasetCSV/OVS.csv",
                                                  "InSDN_DatasetCSV/metasploitable-2.csv"]),
         "usb": ("usbids1", ["REGULAR", "Hulk-NoDefense", "TCPFlood-NoDefense", "Slowloris-NoDefense", "Slowhttptest-NoDefense"])}
# our name: (CIC-IDS2017 / USB-IDS-1 column, InSDN column, HIKARI column(s))
MAP = {
    "duration_us": ("Flow Duration", "Flow Duration", "flow_duration"),
    "fwd_pkts": ("Total Fwd Packet", "Tot Fwd Pkts", "fwd_pkts_tot"),
    "bwd_pkts": ("Total Bwd packets", "Tot Bwd Pkts", "bwd_pkts_tot"),
    "fwd_bytes": ("Total Length of Fwd Packet", "TotLen Fwd Pkts", "fwd_pkts_payload.tot"),
    "bwd_bytes": ("Total Length of Bwd Packet", "TotLen Bwd Pkts", "bwd_pkts_payload.tot"),
    "fwd_len_max": ("Fwd Packet Length Max", "Fwd Pkt Len Max", "fwd_pkts_payload.max"),
    "fwd_len_min": ("Fwd Packet Length Min", "Fwd Pkt Len Min", "fwd_pkts_payload.min"),
    "fwd_len_mean": ("Fwd Packet Length Mean", "Fwd Pkt Len Mean", "fwd_pkts_payload.avg"),
    "fwd_len_std": ("Fwd Packet Length Std", "Fwd Pkt Len Std", "fwd_pkts_payload.std"),
    "bwd_len_max": ("Bwd Packet Length Max", "Bwd Pkt Len Max", "bwd_pkts_payload.max"),
    "bwd_len_min": ("Bwd Packet Length Min", "Bwd Pkt Len Min", "bwd_pkts_payload.min"),
    "bwd_len_mean": ("Bwd Packet Length Mean", "Bwd Pkt Len Mean", "bwd_pkts_payload.avg"),
    "bwd_len_std": ("Bwd Packet Length Std", "Bwd Pkt Len Std", "bwd_pkts_payload.std"),
    "len_max": ("Packet Length Max", "Pkt Len Max", "flow_pkts_payload.max"),
    "len_min": ("Packet Length Min", "Pkt Len Min", "flow_pkts_payload.min"),
    "len_mean": ("Packet Length Mean", "Pkt Len Mean", "flow_pkts_payload.avg"),
    "iat_mean": ("Flow IAT Mean", "Flow IAT Mean", "flow_iat.avg"),
    "iat_std": ("Flow IAT Std", "Flow IAT Std", "flow_iat.std"),
    "iat_max": ("Flow IAT Max", "Flow IAT Max", "flow_iat.max"),
    "iat_min": ("Flow IAT Min", "Flow IAT Min", "flow_iat.min"),
    "fwd_iat_tot": ("Fwd IAT Total", "Fwd IAT Tot", "fwd_iat.tot"),
    "fwd_iat_mean": ("Fwd IAT Mean", "Fwd IAT Mean", "fwd_iat.avg"),
    "fwd_iat_std": ("Fwd IAT Std", "Fwd IAT Std", "fwd_iat.std"),
    "fwd_iat_max": ("Fwd IAT Max", "Fwd IAT Max", "fwd_iat.max"),
    "fwd_iat_min": ("Fwd IAT Min", "Fwd IAT Min", "fwd_iat.min"),
    "bwd_iat_tot": ("Bwd IAT Total", "Bwd IAT Tot", "bwd_iat.tot"),
    "bwd_iat_mean": ("Bwd IAT Mean", "Bwd IAT Mean", "bwd_iat.avg"),
    "bwd_iat_std": ("Bwd IAT Std", "Bwd IAT Std", "bwd_iat.std"),
    "bwd_iat_max": ("Bwd IAT Max", "Bwd IAT Max", "bwd_iat.max"),
    "bwd_iat_min": ("Bwd IAT Min", "Bwd IAT Min", "bwd_iat.min"),
    "fwd_header": ("Fwd Header Length", "Fwd Header Len", "fwd_header_size_tot"),
    "bwd_header": ("Bwd Header Length", "Bwd Header Len", "bwd_header_size_tot"),
    "fwd_data_pkts": ("Fwd Act Data Pkts", "Fwd Act Data Pkts", "fwd_data_pkts_tot"),
}
RATES = ["bytes_s", "pkts_s", "fwd_pkts_s", "bwd_pkts_s"]
PORTS = ["src_port_class", "dst_port_class"]


def read(net, src, nrows=None):
    """Mapped features before any selection, label (0/1), attack name, start time (ms; row order for HIKARI)."""
    where, names = FILES[net]
    col = {"cic17": 0, "usb": 0, "insdn": 1, "hikari": 2}[net]
    sp, dp, lab = ("originp", "responp", "Label") if net == "hikari" else ("Src Port", "Dst Port", "Label")
    out = []
    for n in names:
        fh = gzip.open(Path(src) / where / f"{n}.csv.gz") if net == "usb" else zipfile.ZipFile(Path(src) / where).open(n)
        extra = ["traffic_category", "originh", "responh"] if net == "hikari" else ["Timestamp"]
        want = [c for m in MAP.values() for c in ([m[col]] if isinstance(m[col], str) else m[col])] + [sp, dp, lab] + extra
        d = pd.read_csv(fh, usecols=lambda c: c.strip() in want, low_memory=False, nrows=nrows)
        d.columns = [c.strip() for c in d.columns]
        assert set(want) == set(d.columns), set(want) ^ set(d.columns)
        f = {}
        for k, m in MAP.items():
            c = [m[col]] if isinstance(m[col], str) else list(m[col])
            f[k] = sum(pd.to_numeric(d[x], errors="coerce").to_numpy(np.float64) for x in c)
        f["src_port_class"], f["dst_port_class"] = port_class(d[sp].to_numpy()), port_class(d[dp].to_numpy())
        r = pd.DataFrame(f)
        if net == "hikari":
            # 91% of the attack flows are listed twice, once more as "Benign" or "Background" (same addresses, ports,
            # duration and inter-arrival times, different uid): keep the attack row only
            key = [d[c] for c in ("originh", "originp", "responh", "responp", "flow_duration")] + \
                  [r[c] for c in ("fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes", "iat_std")]
            hit = d["Label"].groupby(key).transform("max").to_numpy() == 1
            r["drop"] = hit & (d["Label"].to_numpy() == 0) & ((r.fwd_pkts + r.bwd_pkts) >= 2)
            r["attack"], r["y"], r["t"] = d["traffic_category"].str.strip(), d["Label"].astype(int), np.arange(len(d))
        else:
            a = d[lab].astype(str).str.strip()
            a = a.where(~a.str.endswith("- Attempted"), "BENIGN").replace({"Normal": "BENIGN"}).str.replace("-NoDefense", "", regex=False)
            t = pd.to_datetime(d["Timestamp"].astype(str), format=None if net == "cic17" else "mixed", dayfirst=net != "cic17")
            r["attack"], r["y"], r["t"] = a, (a != "BENIGN").astype(int), (t - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
        out.append(r)
    r = pd.concat(out, ignore_index=True)
    if net == "hikari":
        r["duration_us"] *= 1e6  # zeek reports seconds
        r.loc[r.y == 0, "attack"] = "BENIGN"
        print(f"hikari: {int(r['drop'].sum())} benign copies of attack flows removed", flush=True)
        r = r[~r["drop"]].drop(columns="drop").reset_index(drop=True)
    return r


def finish(r):
    """Shared clean-up: placeholders to 0, rates recomputed from the same counts and duration."""
    f = list(MAP)
    r[f] = r[f].replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0)
    s = r["duration_us"].to_numpy() / 1e6
    inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)
    r["len_mean"] = (r.fwd_bytes + r.bwd_bytes) / np.maximum(r.fwd_pkts + r.bwd_pkts, 1)
    r["bytes_s"], r["pkts_s"] = (r.fwd_bytes + r.bwd_bytes) * inv, (r.fwd_pkts + r.bwd_pkts) * inv
    r["fwd_pkts_s"], r["bwd_pkts_s"] = r.fwd_pkts * inv, r.bwd_pkts * inv
    return r


FEATURES = list(MAP) + RATES + PORTS


def build(net, src, out):
    """Same subsets, caps and allocation as the NF-v3 pack (lono.prepare_data)."""
    from lono.prepare_data import SEED, _allocate
    r = finish(read(net, src))
    n0 = len(r)
    r = r[(r.fwd_pkts + r.bwd_pkts) >= 2].reset_index(drop=True)
    y, attack = r.y.to_numpy(), r.attack.to_numpy().astype(str)
    rng = np.random.default_rng([SEED, sum(map(ord, net))])
    parts = _allocate(rng, y, attack)
    d = Path(out) / "_npy"
    d.mkdir(parents=True, exist_ok=True)
    X, t = r[FEATURES].to_numpy(np.float64), r.t.to_numpy(np.int64)
    info = {"rows_read": n0, "rows_kept": len(r), "classes": {k: int(v) for k, v in r.attack.value_counts().items()}, "splits": {}}
    for s, ix in parts.items():
        ix = np.sort(ix)
        names, codes = np.unique(attack[ix], return_inverse=True)
        for k, v in (("X", X[ix]), ("y", y[ix].astype(np.int8)), ("t", t[ix]), ("a", codes.astype(np.int16))):
            np.save(d / f"{net}_{s}_{k}.npy", v)
        (d / f"{net}_{s}_a.json").write_text(json.dumps(["Benign" if x == "BENIGN" else x for x in names.tolist()]))
        info["splits"][s] = {k: int(c) for k, c in zip(names, np.bincount(codes))}
    (Path(out) / f"{net}_info.json").write_text(json.dumps(info, indent=1))
    print(net, json.dumps(info), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/ext")
    ap.add_argument("--out", default="data/ext-data")
    ap.add_argument("--net", choices=list(FILES), required=True)
    a = ap.parse_args()
    build(a.net, a.src, a.out)
