"""Build the fixed data pack from the full NetFlow v3 parquet files.

Run once (needs about 12 GB RAM for CSE-CIC-IDS2018). The pack is identical
for every method and every analysis.

For each network three disjoint random splits are drawn (fixed seed):
  dev_fit  : rows a candidate program may `fit` on when the network is a source
  dev_eval : rows used to score the program when the network is a held-out source
  test     : rows used ONLY when the network is the blind target (never seen
             during training or selection)

Usage:
  python -m lono.prepare_data --src <dir with nf_*_v3.parquet | zip with data/processed/nf_*_v3.parquet> --out data/lono-data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lono.features import NETWORKS, PACK_FEATURES, RAW_KEEP, TTL, port_class

SEED = 20261219

# (benign cap, attack cap, max fraction of the class pool, minimum rows per attack class)
SPLITS = {
    "dev_fit": dict(benign=40_000, attack=10_000, frac=0.25, min_class=200),
    "dev_eval": dict(benign=60_000, attack=15_000, frac=0.35, min_class=300),
    "test": dict(benign=1_000_000, attack=300_000, frac=1.00, min_class=2_000),
}


def _log(msg: str) -> None:
    print(f"[prepare {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _find_parquet(src: Path, name: str, tmp: Path) -> Path:
    if src.is_dir():
        for cand in [src / f"{name}.parquet", src / "data" / "processed" / f"{name}.parquet"]:
            if cand.exists():
                return cand
        raise FileNotFoundError(f"{name}.parquet not found under {src}")
    # a zip holding data/processed/<name>.parquet
    member = f"data/processed/{name}.parquet"
    out = tmp / f"{name}.parquet"
    if not out.exists():
        _log(f"extracting {member} from {src.name}")
        with zipfile.ZipFile(src) as z, z.open(member) as fi, open(out, "wb") as fo:
            while True:
                b = fi.read(1 << 24)
                if not b:
                    break
                fo.write(b)
    return out


def _allocate(rng: np.random.Generator, label: np.ndarray, attack: np.ndarray) -> dict[str, np.ndarray]:
    """Return row indices per split; splits are disjoint."""
    benign_idx = np.flatnonzero(label == 0)
    rng.shuffle(benign_idx)
    att_classes = sorted(set(attack[label == 1].tolist()))
    class_pools = {}
    for c in att_classes:
        idx = np.flatnonzero((label == 1) & (attack == c))
        rng.shuffle(idx)
        class_pools[c] = idx
    n_att_total = sum(len(v) for v in class_pools.values())

    out: dict[str, list[np.ndarray]] = {k: [] for k in SPLITS}
    b_pos = 0
    c_pos = {c: 0 for c in att_classes}
    n_b = len(benign_idx)
    for split, cfg in SPLITS.items():
        # benign
        remaining = n_b - b_pos
        take = min(cfg["benign"], int(cfg["frac"] * n_b) if cfg["frac"] < 1 else remaining, remaining)
        out[split].append(benign_idx[b_pos:b_pos + take])
        b_pos += take
        # attacks, proportional with a per-class floor
        target_total = min(cfg["attack"], int(cfg["frac"] * n_att_total) if cfg["frac"] < 1 else n_att_total)
        for c in att_classes:
            pool = class_pools[c]
            avail = len(pool) - c_pos[c]
            if avail <= 0:
                continue
            share = len(pool) / max(n_att_total, 1)
            want = max(int(round(target_total * share)), cfg["min_class"])
            if cfg["frac"] < 1:
                want = min(want, int(np.ceil(cfg["frac"] * len(pool))))
            take = min(want, avail)
            out[split].append(pool[c_pos[c]:c_pos[c] + take])
            c_pos[c] += take
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def build_network(key: str, src: Path, out_dir: Path, tmp: Path) -> dict:
    name, display = NETWORKS[key]
    path = _find_parquet(src, name, tmp)
    _log(f"{key}: reading labels from {path.name}")
    pf = pq.ParquetFile(path)
    lab_tab = pf.read(columns=["Label", "Attack"])
    label = np.asarray(lab_tab["Label"].to_numpy(zero_copy_only=False), dtype=np.float64)
    label = (np.nan_to_num(label, nan=0.0) > 0.5).astype(np.int8)
    attack = np.asarray(lab_tab["Attack"].to_numpy(zero_copy_only=False)).astype(str)
    del lab_tab
    rng = np.random.default_rng(SEED + sum(map(ord, key)))
    splits = _allocate(rng, label, attack)

    want_cols = RAW_KEEP + TTL + ["L4_SRC_PORT", "L4_DST_PORT", "FLOW_START_MILLISECONDS"]
    _log(f"{key}: reading {len(want_cols)} feature columns ({pf.metadata.num_rows:,} rows)")
    tab = pf.read(columns=want_cols)

    info = {"network": key, "display": display, "source_rows": int(pf.metadata.num_rows),
            "source_benign": int((label == 0).sum()), "source_attack": int((label == 1).sum()),
            "splits": {}}
    # IAT unit diagnostic on the full file (unit not stated by the dataset authors)
    dur = np.asarray(tab["FLOW_DURATION_MILLISECONDS"].to_numpy(zero_copy_only=False), dtype=np.float64)
    iat = np.asarray(tab["SRC_TO_DST_IAT_MAX"].to_numpy(zero_copy_only=False), dtype=np.float64)
    m = dur > 0
    info["iat_unit_check"] = {
        "frac_iatmax_le_duration": float(np.mean(iat[m] <= dur[m] * 1.001)) if m.any() else None,
        "frac_iatmax_le_duration_x1000": float(np.mean(iat[m] <= dur[m] * 1000)) if m.any() else None,
        "note": "if the first is ~1, IAT and duration share a unit (ms)",
    }
    del dur, iat

    for split, idx in splits.items():
        sub = tab.take(pa.array(idx))
        cols = {}
        nan_fill = {}
        for c in RAW_KEEP + TTL:
            v = np.asarray(sub[c].to_numpy(zero_copy_only=False), dtype=np.float64)
            bad = ~np.isfinite(v)
            if bad.any():
                nan_fill[c] = int(bad.sum())
                v[bad] = 0.0
            cols[c] = v.astype(np.float32)
        cols["SRC_PORT_CLASS"] = port_class(sub["L4_SRC_PORT"].to_numpy(zero_copy_only=False))
        cols["DST_PORT_CLASS"] = port_class(sub["L4_DST_PORT"].to_numpy(zero_copy_only=False))
        data = {c: cols[c] for c in PACK_FEATURES}
        data["t"] = np.asarray(sub["FLOW_START_MILLISECONDS"].to_numpy(zero_copy_only=False), dtype=np.int64)
        data["y"] = label[idx]
        data["attack"] = attack[idx]
        out_tab = pa.table(data)
        fn = out_dir / f"{key}_{split}.parquet"
        pq.write_table(out_tab, fn, compression="zstd")
        att_counts = {str(k): int(v) for k, v in zip(*np.unique(attack[idx][label[idx] == 1], return_counts=True))}
        info["splits"][split] = {
            "rows": int(len(idx)), "benign": int((label[idx] == 0).sum()), "attack": int((label[idx] == 1).sum()),
            "attack_classes": att_counts, "nan_or_inf_filled": nan_fill,
            "file": fn.name, "sha256": _sha256(fn),
        }
        _log(f"{key}/{split}: {len(idx):,} rows (benign {info['splits'][split]['benign']:,}, "
             f"attack {info['splits'][split]['attack']:,})")
    # disjointness guard
    a, b, c = (set(splits[s].tolist()) for s in SPLITS)
    assert not (a & b) and not (a & c) and not (b & c), "splits overlap"
    return info


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir with nf_*_v3.parquet, or a zip with data/processed/nf_*_v3.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default=None, help="where to extract parquet files from a zip")
    ap.add_argument("--networks", nargs="*", default=list(NETWORKS))
    ap.add_argument("--zip", default=None, help="also write the pack as this zip file")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.tmp or (out.parent / "_extract"))
    tmp.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "splits_config": SPLITS, "features": PACK_FEATURES,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "networks": {}}
    for key in args.networks:
        manifest["networks"][key] = build_network(key, src, out, tmp)
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    _log(f"manifest written: {out / 'manifest.json'}")
    if args.zip:
        zp = Path(args.zip)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as z:
            for p in sorted(out.iterdir()):
                z.write(p, arcname=f"lono-data/{p.name}")
        _log(f"zip written: {zp} ({zp.stat().st_size / 1e6:.1f} MB) sha256={_sha256(zp)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
