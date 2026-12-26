"""Recompute the reported results from the stored ones, in a temporary copy, and compare. Needs no dataset.

    python check_release.py [--workers 2] [--keep DIR]
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIRM = {"LONO_EXP": "configs/confirm.yaml"}
# (module and arguments, files it writes, environment); a stage starts when the one before has finished
STAGES = [
    [("tools.c2_n123", ["c2/phase8/n123.json"], {}), ("tools.c2_n5_report", ["c2/phase8/n5.json"], {}), ("tools.c2_e_report", ["c2/phase5/results.json"], {}),
     ("tools.c2_e6_report", ["c2/phase6/results.json"], {}), ("tools.c2_mech_report", ["c2/phase7/results.json"], {}), ("tools.c2_reanalysis", ["c2/phase8/reanalysis.json"], {}),
     ("tools.c2_choice_paired", ["c2/phase8/choice_paired.json"], {}), ("tools.c2_confirm_freeze", ["c2/phase9/frozen_loso.json"], {}), ("tools.c2_primary", ["c2/phase9/primary.json"], CONFIRM), ("tools.c2_gap", ["c2/phase9/gap.json"], CONFIRM),
     ("tools.c2_family", ["c2/phase9/family.json"], CONFIRM), ("tools.c2_nolen report c2/phase9/nolen_runs", ["c2/phase9/nolen.json"], CONFIRM), ("tools.c2_noport report c2/phase9/noport_runs", ["c2/phase9/noport.json"], CONFIRM)],
    [("tools.c2_pool", ["c2/phase9/pool.json"], CONFIRM), ("tools.c2_choice_spread", ["c2/phase8/choice_spread.json"], {}), ("tools.c2_nolen_diff", ["c2/phase9/nolen_diff.json"], CONFIRM),
     ("tools.c2_control report c2/phase9/control_runs", ["c2/phase9/control.json"], CONFIRM), ("tools.c2_decomp c2/phase9/control_runs", ["c2/phase9/decomp.json"], CONFIRM),
     ("tools.c2_single", ["c2/phase9/single.json"], CONFIRM), ("tools.c2_thresh", ["c2/phase10/thresh.json"], CONFIRM)],
    [("tools.c2_paper5", ["tables/tables.md"], {})]]


def differ(a, b, at=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [f"{at}: keys"] if a.keys() != b.keys() else [d for k in a for d in differ(a[k], b[k], f"{at}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        return [f"{at}: length"] if len(a) != len(b) else [d for i, (x, y) in enumerate(zip(a, b)) for d in differ(x, y, f"{at}/{i}")]
    if isinstance(a, float) or isinstance(b, float):
        ok = a is not None and b is not None and (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) or (math.isnan(a) and math.isnan(b)))
        return [] if ok else [f"{at}: {a} / {b}"]
    return [] if a == b else [f"{at}: {a} / {b}"]


def step(q, tmp):
    cmd, files, env = q
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", *cmd.split()], cwd=tmp, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONPATH": ".", "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore", **env})
    bad = [r.stderr[-1500:]] if r.returncode else []
    if cmd == "tools.c2_paper5" and not bad:
        (tmp / files[0]).write_text(r.stdout.strip() + "\n", encoding="utf-8")
    for f in files if not bad else []:
        a, b = (ROOT / f).read_text(encoding="utf-8"), (tmp / f).read_text(encoding="utf-8")
        bad += differ(json.loads(a), json.loads(b), f) if f.endswith("json") else [f"{f}: text differs"] if a != b else []
    print("ok  " if not bad else "FAIL", f"{cmd}  ({time.time() - t0:.0f} s)", *bad[:5], sep="\n     " if bad else " ", flush=True)
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)  # each step starts processes of its own; more workers need more memory
    ap.add_argument("--keep", help="work in this new directory and keep it")
    a = ap.parse_args()
    sums = [q.split("  ", 1) for q in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()]
    wrong = [n for h, n in sums if not (ROOT / n).exists() or hashlib.sha256((ROOT / n).read_bytes()).hexdigest() != h]
    print(f"checksums: {len(sums) - len(wrong)} of {len(sums)} ok", *wrong, flush=True)
    tmp = Path(a.keep or tempfile.mkdtemp()) / "copy"
    shutil.copytree(ROOT, tmp, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"))
    ok = not wrong
    for s in STAGES:
        with ThreadPoolExecutor(a.workers) as ex:
            ok &= all(list(ex.map(lambda q: step(q, tmp), s)))
    if not a.keep:
        shutil.rmtree(tmp.parent, ignore_errors=True)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(not ok)
