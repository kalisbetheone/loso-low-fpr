"""Shared helpers: config, paths, data pack loading, logging."""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from lono.features import PACK_FEATURES, feature_names

CODE_ROOT = Path(__file__).resolve().parent.parent


def log(tag: str, msg: str) -> None:
    print(f"[{tag} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@lru_cache(maxsize=4)
def load_exp(path: str | None = None) -> dict:
    path = path or os.environ.get("LONO_EXP") or str(CODE_ROOT / "configs" / "experiment.yaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pack = Path(cfg["pack_dir"])
    if not pack.is_absolute():
        pack = CODE_ROOT / pack
    cfg["pack_dir"] = str(pack)
    cfg["_path"] = str(path)
    return cfg


def sources_for(target: str, cfg: dict) -> list[str]:
    return [n for n in cfg["networks"] if n != target]


def cache_dir(cfg: dict) -> Path:
    d = Path(cfg["pack_dir"]) / "_npy"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_cache(cfg: dict, verbose: bool = True) -> None:
    """Convert pack parquet files into memory-mappable .npy files (once per machine)."""
    import pyarrow.parquet as pq

    pack = Path(cfg["pack_dir"])
    out = cache_dir(cfg)
    for net in cfg["networks"]:
        for split in ("dev_fit", "dev_eval", "test"):
            stem = f"{net}_{split}"
            if (out / f"{stem}_X.npy").exists():
                continue
            tab = pq.read_table(pack / f"{stem}.parquet")
            X = np.column_stack([np.asarray(tab[c].to_numpy(), dtype=np.float64) for c in PACK_FEATURES])
            np.save(out / f"{stem}_X.npy", X)
            np.save(out / f"{stem}_y.npy", np.asarray(tab["y"].to_numpy(), dtype=np.int8))
            np.save(out / f"{stem}_t.npy", np.asarray(tab["t"].to_numpy(), dtype=np.int64))
            att = np.asarray(tab["attack"].to_numpy(zero_copy_only=False)).astype(str)
            names, codes = np.unique(att, return_inverse=True)
            np.save(out / f"{stem}_a.npy", codes.astype(np.int16))
            with open(out / f"{stem}_a.json", "w") as f:
                json.dump(names.tolist(), f)
            if verbose:
                log("cache", f"{stem}: X{X.shape} benign={(tab['y'].to_numpy() == 0).sum():,}")


def load_split(cfg: dict, net: str, split: str, with_x: bool = True) -> dict:
    d = cache_dir(cfg)
    stem = f"{net}_{split}"
    out = {
        "y": np.load(d / f"{stem}_y.npy"),
        "t": np.load(d / f"{stem}_t.npy"),
        "a": np.load(d / f"{stem}_a.npy"),
    }
    with open(d / f"{stem}_a.json") as f:
        out["a_names"] = json.load(f)
    if with_x:
        X = np.load(d / f"{stem}_X.npy", mmap_mode="r")
        ncol = len(feature_names(cfg.get("include_ttl", False)))
        out["X"] = np.ascontiguousarray(X[:, :ncol])
    return out


def time_blocks(t: np.ndarray, k: int) -> np.ndarray:
    """Assign each row to one of k blocks by time quantile (ties broken by order)."""
    order = np.argsort(t, kind="stable")
    blocks = np.empty(len(t), dtype=np.int32)
    blocks[order] = (np.arange(len(t)) * k) // max(len(t), 1)
    return blocks


def write_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out
