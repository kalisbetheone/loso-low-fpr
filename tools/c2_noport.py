"""the grid without the two port-class features, seed 0, CICFlowMeter-style family.

machine 1: python -m tools.c2_noport pack <out dir>
machine 2:  python -m tools.c2_noport check | run --part 0|1 --out <dir>
machine 1: python -m tools.c2_noport report <dir with *.jsonl>
LR and MLP are run with and without the features on the same machine; tree baselines are the stored runs.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import tools.c2_check as C  # noqa: E402
from tools.c2_phase2 import fast_pauc, tpr_of  # noqa: E402

SRC, NEW, PKG, D = ("cic17", "hikari", "insdn", "usb"), ("cupid", "rosids", "lspr6"), Path("noport_pkg"), {}
TRAINS = [t for k in (2, 3, 4) for t in itertools.combinations(SRC, k)]
CHECK = [("lgbm00", ("cic17", "hikari", "insdn")), ("et04", ("cic17", "hikari", "usb")), ("rf09", ("hikari", "insdn", "usb"))]


def det(y, q):
    return 100 * float(tpr_of(fast_pauc(y, q)))


def init():
    for p in PKG.glob("*.npz"):
        z = np.load(p)
        D[p.stem] = (z["X"], z["y"].astype(int))


def job(cid, train, ports):
    if not D:
        init()
    c = next(c for c in C.configs() if c["id"] == cid)
    keep = np.arange(39) if ports else np.arange(37)  # the two port classes are the last columns
    X, y = np.vstack([D[f"fit_{n}"][0] for n in train])[:, keep], np.concatenate([D[f"fit_{n}"][1] for n in train])
    m, needs = C.build(c)
    sc = None
    if needs:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(np.log1p(np.maximum(X, 0.0)).astype(np.float64))
        X = C._prep(X, sc)
    m.fit(X, y)
    r = {"cfg": cid, "train": list(train), "ports": ports, "dev": {}, "test": {}}
    names = [n for n in SRC if n not in train]
    for part, nets in (("dev", names), ("test", names if len(train) == 3 else NEW if len(train) == 4 else [])):
        for n in nets:
            Z, z = D[f"{part}_{n}"]
            Z = Z[:, keep]
            r[part][n] = det(z, m.predict_proba(C._prep(Z, sc) if sc is not None else Z)[:, 1])
    return r


def jobs():
    a = [(c["id"], t, False) for c in C.configs() for t in TRAINS] + [(c["id"], t, True) for c in C.configs() if c["family"] in ("lr", "mlp") for t in TRAINS]
    return [a[i] for i in np.random.default_rng(3).permutation(len(a))]


def pack(out):
    import tools.c2_e_run as E
    from lono.common import load_exp
    from tools.ext_prepare import FEATURES
    assert FEATURES[37:] == ["src_port_class", "dst_port_class"]
    os.environ["LONO_EXP"] = "configs/confirm.yaml"
    cfg, out = load_exp("configs/confirm.yaml"), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ref = {}
    for r in map(json.loads, open("c2/phase8/ext_s0/raw.jsonl")):
        for c, t in CHECK:
            if r["cfg"] == c and tuple(r["train"]) == t:
                ref[f"{c}|{','.join(t)}"] = {n: 100 * float(tpr_of(v)) for n, v in r["res"]["target"].items()}
    assert len(ref) == len(CHECK)
    with zipfile.ZipFile(out / "noport-pkg.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for n in (*SRC, *NEW):
            E.MASKS = Path("c2/phase6/masks" if n in SRC else "c2/phase9/masks")
            for name, split in (("fit", "dev_fit"), ("dev", "dev_eval"), ("test", "test")):
                if n in NEW and name != "test":
                    continue
                b = C.test_rows(cfg, n) if name == "test" else None
                X, y, t = C._load(cfg, n, split, 39, b)
                k = E.protocol_rows(n, split, y, t, "P2", b)
                with z.open(f"noport_pkg/{name}_{n}.npz", "w") as f:
                    np.savez(f, X=X[k], y=y[k])
        z.writestr("noport_pkg/ref.json", json.dumps(ref))
        for f in [*Path("lono").glob("*.py"), *(Path("tools") / f"{m}.py" for m in ("c2_check", "c2_phase2", "c2_noport")), Path("configs/confirm.yaml")]:
            z.write(f, f.as_posix())
    print("packed", round((out / "noport-pkg.zip").stat().st_size / 1e6, 1), "MB,", len(jobs()), "jobs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pack", "check", "run", "report"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.what == "pack":
        return pack(a.dir)
    if a.what == "report":
        return report(Path(a.dir))
    if a.what == "check":
        ref, bad = json.loads((PKG / "ref.json").read_text()), 0
        for c, t in CHECK:
            for n, v in ref[f"{c}|{','.join(t)}"].items():
                got = job(c, t, True)["test"][n]
                print(c, n, "stored", round(v, 6), "here", round(got, 6), flush=True)
                bad += abs(got - v) > 1e-6
        print("CHECK OK" if not bad else "DIFFERENT")
        sys.exit(bool(bad))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    f = Path(a.out) / f"part{a.part}.jsonl"
    done = {(r["cfg"], tuple(r["train"]), r["ports"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    todo = [j for j in jobs()[a.part::2] if j not in done][:a.limit]
    print(f"part {a.part}: {len(todo)} runs to do, {len(done)} done", flush=True)
    t0, buf = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, q in enumerate(as_completed([ex.submit(job, *j) for j in todo]), 1):
            buf.append(json.dumps(q.result()) + "\n")
            if k % 40 == 0 or k == len(todo):
                with open(f, "a", encoding="utf-8") as fh:
                    fh.write("".join(buf))
                buf, e = [], time.time() - t0
                print(f"{k}/{len(todo)}  {e / 60:.0f} min, left ~{e / k * (len(todo) - k) / 60:.0f} min", flush=True)
    print("DONE")


def report(src):
    from tools.c2_n5_report import FAMS, IDS, View, ci, rho
    R = {(r["cfg"], tuple(r["train"]), r["ports"]): r for f in sorted(src.rglob("*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}
    miss = [j for j in jobs() if j not in R]
    if miss:
        raise SystemExit(f"incomplete: {len(miss)} missing, e.g. {miss[:3]}")
    from tools.c2_confirm_eval import detections, frozen
    v, own, md, res = View("ext_s0", "ext"), {"lr", "mlp"}, [], {}
    assert "ext" in FAMS
    for T in (*SRC, *NEW):
        S = [n for n in SRC if n != T]
        tr = tuple(S)
        no = np.array([R[(i, tr, False)]["test"][T] for i in IDS])
        L = np.array([[R[(i, tuple(m for m in S if m != n), False)]["dev"][n] for n in S] for i in IDS]).mean(1)
        if T in NEW:
            t0, l0 = detections(T)[0], frozen("whole", 0)
        else:
            t0, l0 = v.target(T), v.loso(T)[0]
        t1, l1 = np.array(t0), np.array(l0)
        for k, i in enumerate(IDS):
            if i.rstrip("0123456789") in own:  # same machine as the ablation
                t1[k] = R[(i, tr, True)]["test"][T]
                l1[k] = np.mean([R[(i, tuple(m for m in S if m != n), True)]["dev"][n] for n in S])
        t1, l1, no, L = (np.round(q, 9) for q in (t1, l1, no, L))  # zeros differ by 1e-18 between code paths; keep them tied
        top = lambda l, t: float(t[np.argsort(-l, kind="stable")[:10]].mean())  # noqa: E731
        res[T] = {"with": [ci(*rho(l1, t1)), top(l1, t1), float(t1.mean()), float(t1.max())], "without": [ci(*rho(L, no)), top(L, no), float(no.mean()), float(no.max())]}
        (p1, d1), (p0, d0) = rho(l1, t1), rho(L, no)  # draws are paired over configurations
        res[T]["delta"] = ci(p0 - p1, d0 - d1)
        for w, t in (("with", t1), ("without", no)):
            r, a, b, c = res[T][w]
            tens = t[np.random.default_rng(20261228).random((20000, 200)).argpartition(10, axis=1)[:, :10]].mean(1)
            q = np.percentile(tens, [2.5, 97.5])
            p = min(1.0, 2 * min((1 + (tens >= a - 1e-9).sum()) / 20001, (1 + (tens <= a + 1e-9).sum()) / 20001))
            res[T][w] += [q.tolist(), float(p)]
            dl = "" if w == "with" else "{:+.2f} [{:+.2f}, {:+.2f}]".format(*res[T]["delta"])
            md.append(f"| {T} | {w} | {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] | {dl} | {a:.1f} | {b:.1f} [{q[0]:.1f}, {q[1]:.1f}] | {p:.3f} | {c:.1f} |")
    md = ["# Without the two port-class features (post hoc, seed 0, whole-network scoring)", "", "p: LOSO top-10 against random tens, two-sided, one seed, not corrected. Change: rho without minus rho with, paired bootstrap.", "",
          "| network | port classes | rho | change | LOSO top-10 | mean of 200 [95% of random tens] | p | best |", "|" + "---|" * 8] + md
    Path("c2/phase9/noport.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    Path("c2/phase9/noport.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
