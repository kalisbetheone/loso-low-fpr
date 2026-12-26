"""Stage 5 analyses on stored scores (the analysis plan): E4a (evaluation-side de-duplication), E3 (attack classes)
and the cross-fitted oracle of E1. Seed 0, no retraining.

    python -m tools.c2_e_stored        -> c2/phase5/stored.npz, stored_results.json
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tools.c2_check as C
from lono.common import cache_dir, load_exp, time_blocks
from tools.c2_e_run import protocol_rows
from tools.c2_phase2 import MAX_FPR, _pauc_curve, fast_pauc

OUT = Path("c2/phase5")
SRC = Path("c2/phase3/b2/scores_src")
TGT = Path("c2/phase2/scores")
TARGETS = ["unsw", "ton"]
GROUPS = {
    "dos": {"unsw": ["DoS"], "ton": ["ddos", "dos"], "bot": ["DDoS", "DoS"],
            "cic18": ["DDOS_attack-HOIC", "DDOS_attack-LOIC-UDP", "DDoS_attacks-LOIC-HTTP", "DoS_attacks-GoldenEye",
                      "DoS_attacks-Hulk", "DoS_attacks-SlowHTTPTest", "DoS_attacks-Slowloris"]},
    "recon": {"unsw": ["Reconnaissance"], "ton": ["scanning"], "bot": ["Reconnaissance"]},
    "bruteforce": {"ton": ["password"], "cic18": ["FTP-BruteForce", "SSH-Bruteforce"]},
    "web": {"ton": ["injection", "xss"], "cic18": ["Brute_Force_-Web", "Brute_Force_-XSS", "SQL_Injection"]},
    "backdoor": {"unsw": ["Backdoor"], "ton": ["Backdoor"]},
}
MIN_BLOCK = 10  # a class counts towards the macro mean of a source time block only with this many flows


def class_paucs(a, s, classes, benign):
    """pAUC@1% of each attack class against all benign flows (class code -> value)."""
    o = np.argsort(-s, kind="stable")
    a, s = a[o], s[o]
    neg = a == benign
    N = neg.sum()
    L = min(len(s), int(np.searchsorted(np.cumsum(neg), MAX_FPR * N + 1, side="left")) + 1)
    while L < len(s) and s[L] == s[L - 1]:
        L += 1
    e = np.flatnonzero(np.r_[s[1:L] != s[:L - 1], True])
    if L < len(s):
        fp = np.r_[0, np.cumsum(neg[:L])[e]] / N
    else:
        fp = np.r_[0, np.cumsum(neg)[e]] / N
    out = {}
    for c in classes:
        pos = a == c
        P = pos.sum()
        out[c] = float(_pauc_curve(fp, np.r_[0, np.cumsum(pos[:L])[e]] / P)) if P else np.nan
    return out


def load(net, split):
    d = cache_dir(load_exp())
    f = lambda k: np.load(d / f"{net}_{split}_{k}.npy")  # noqa: E731
    return f("y").astype(np.int8), f("t"), f("a").astype(int), json.loads((d / f"{net}_{split}_a.json").read_text())


def codes(net, names, groups):
    want = {x for g in groups for x in GROUPS[g].get(net, [])}
    miss = want - set(names)
    assert not miss, (net, miss)
    return [names.index(x) for x in want]


def one_target(T):
    cfgs = C.configs()
    nets = list(load_exp()["networks"])
    S = [n for n in nets if n != T]
    here = {g for g, m in GROUPS.items() if T in m}
    matched = {g for g in here if any(v in GROUPS[g] for v in S)}
    m = np.load(TGT / f"_meta_{T}.npz")
    yt, tt, at = m["y"].astype(np.int8), m["t"], m["a"].astype(int)
    namest = load(T, "test")[3]
    ben = namest.index("Benign")
    cnt = np.bincount(at, minlength=len(namest))
    atk = [i for i in range(len(namest)) if i != ben and cnt[i] >= 50]
    dom = max(atk, key=lambda i: cnt[i])
    mt = codes(T, namest, matched)
    unseen = [i for i in range(len(namest)) if i != ben and i not in mt]
    rows = {p: protocol_rows(T, "test", yt, tt, p, m["rows"]) for p in ("P2", "P2c")}
    half = time_blocks(tt, 20) % 2
    sub = {"nodom": at != dom, "matched": np.isin(at, mt + [ben]), "unseen": np.isin(at, unseen + [ben])}
    R = {k: np.full(len(cfgs), np.nan) for k in
         ["t_orig", "t_P2", "t_P2c", "t_even", "t_odd", "t_macro", "t_nodom", "t_matched", "t_unseen",
          "s_orig", "s_P2", "s_P2c", "s_macro", "s_matched"]}
    cls = np.full((len(cfgs), len(atk)), np.nan)
    ev = {}
    for v in S:
        y, t, a, names = load(v, "dev_eval")
        ev[v] = dict(y=y, a=a, b=time_blocks(t, 3), ben=names.index("Benign"), names=names,
                     mt=codes(v, names, matched), pair="-".join(sorted(x for x in S if x != v)))
        for p in ("P2", "P2c"):
            r = protocol_rows(v, "dev_eval", y, t, p)
            ev[v][p] = (r, time_blocks(t[r], 3))
    for i, c in enumerate(cfgs):
        s = np.load(TGT / f"{c['id']}_{T}.npy").astype(np.float64)
        R["t_orig"][i] = fast_pauc(yt.astype(int), s)
        for p, r in rows.items():
            R[f"t_{p}"][i] = fast_pauc(yt[r].astype(int), s[r])
        for h, k in ((0, "t_even"), (1, "t_odd")):
            R[k][i] = fast_pauc(yt[half == h].astype(int), s[half == h])
        cp = class_paucs(at, s, atk, ben)
        cls[i] = [cp[j] for j in atk]
        R["t_macro"][i] = np.mean(cls[i])
        for k, q in sub.items():
            R[f"t_{k}"][i] = fast_pauc(yt[q].astype(int), s[q])
        u = {k: [] for k in ("orig", "P2", "P2c", "macro", "matched")}
        for v in S:
            e = ev[v]
            sv = np.load(SRC / f"{c['id']}_{e['pair']}_eval_{v}.npy").astype(np.float64)
            for k in range(3):
                q = e["b"] == k
                u["orig"].append(fast_pauc(e["y"][q].astype(int), sv[q]))
                n = np.bincount(e["a"][q], minlength=len(e["names"]))
                present = [j for j in range(len(n)) if j != e["ben"] and n[j] >= MIN_BLOCK]
                u["macro"].append(np.mean(list(class_paucs(e["a"][q], sv[q], present, e["ben"]).values())) if present else np.nan)
                qm = q & np.isin(e["a"], e["mt"] + [e["ben"]])
                u["matched"].append(fast_pauc(e["y"][qm].astype(int), sv[qm]) if e["y"][qm].sum() >= MIN_BLOCK else np.nan)
            for p in ("P2", "P2c"):
                r, b = e[p]
                for k in range(3):
                    u[p].append(fast_pauc(e["y"][r][b == k].astype(int), sv[r][b == k]))
        for k, x in u.items():
            R[f"s_{k}"][i] = np.nanmean(x)
    info = {"classes": [namest[j] for j in atk], "counts": [int(cnt[j]) for j in atk], "dominant": namest[dom],
            "matched_groups": sorted(matched), "unseen": [namest[j] for j in unseen],
            "rows": {p: [int((yt[r] == 0).sum()), int((yt[r] == 1).sum())] for p, r in rows.items()}}
    return T, R, cls, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z, info = {}, {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for T, R, cls, inf in ex.map(one_target, TARGETS):
            z.update({f"{T}/{k}": v for k, v in R.items()})
            z[f"{T}/cls"] = cls
            info[T] = inf
    np.savez(OUT / "stored.npz", **z)
    (OUT / "stored_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
