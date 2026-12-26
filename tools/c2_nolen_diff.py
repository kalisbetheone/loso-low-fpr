"""Post hoc, definition committed before the run: is LOSO's advantage different with and without the length and byte features?

Advantage = detection of LOSO's ten best (mean over all twelve averages and three seeds) minus the mean of all configurations.
Paired bootstrap over hyperparameter settings within families (c2_n123.CNT, 2,000 resamples), LOSO scores kept fixed; the ten best are
taken again in every resample. Reported: advantage(25 features) - advantage(39 features) with its 95% interval, and the same for rho under
whole-network scoring, for all seven targets. A bootstrap of a top-ten rule is rough, so the text calls it approximate.
    LONO_EXP=configs/confirm.yaml python -m tools.c2_nolen_diff   -> c2/phase9/nolen_diff.json   (needs c2/phase9/nolen_input.npz)
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tools.c2_n123 import CNT, wrho
from tools.c2_pool import HOW

with np.load("c2/phase9/nolen_input.npz") as q:
    z = {k: q[k] for k in q.files}
O = np.arange(200)


def adv(w, T, c):
    i, t = np.repeat(O, c.astype(int)), z[f"{w}/t/{T}"]
    out = []
    for h in HOW:
        L = z[f"{w}/L/{T}/{h}"]
        one = i[np.argsort(-L.mean(0)[i], kind="stable")[:10]]
        for s in range(3):
            out += [t[s][i[np.argsort(-L[s][i], kind="stable")[:10]]].mean(), t[s][one].mean()]
    return np.mean(out) - t[:, i].mean()


def rho(w, T, c):
    k = c > 0
    return np.mean([wrho(z[f"{w}/L/{T}/whole"][s][k], z[f"{w}/t/{T}"][s][k], c[k]) for s in range(3)])


def one(T):
    r = {}
    for n, f in (("advantage", adv), ("rho", rho)):
        a = [f(w, T, np.ones(200)) for w in ("with", "without")]
        d = [f("without", T, c) - f("with", T, c) for c in CNT]
        r[n] = {"with": float(a[0]), "without": float(a[1]), "diff": float(a[1] - a[0]), "ci": np.nanpercentile(d, [2.5, 97.5]).tolist()}
    return r


if __name__ == "__main__":
    N = ("cic17", "insdn", "usb", "hikari", "cupid", "rosids", "lspr6")
    with ProcessPoolExecutor(7) as ex:
        res = dict(zip(N, ex.map(one, N)))
    for T in N:
        for n, x in res[T].items():
            print(T, n, {k: np.round(v, 2).tolist() for k, v in x.items()})
    with open("c2/phase9/nolen_diff.json", "w") as f:
        f.write(json.dumps(res, indent=1))
