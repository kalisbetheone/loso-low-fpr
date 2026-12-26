"""Attack categories shared by the networks of the second family, and the within-class time split (the analysis plan)."""

from __future__ import annotations

import numpy as np

from lono.common import load_split

CAT = {"dos": ["DDoS", "DoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS Slowloris", "Hulk", "Slowhttptest", "Slowloris", "TCPFlood"],
       "scan": ["Portscan", "Infiltration - Portscan", "Probing", "Probe"],
       "brute": ["FTP-Patator", "SSH-Patator", "Bruteforce", "Bruteforce-XML", "BFA"],
       "web": ["Web Attack - Brute Force", "Web Attack - SQL Injection", "Web Attack - XSS", "Web-Attack"],
       "bot": ["Botnet", "BOTNET"],
       "miner": ["XMRIGCC CryptoMiner"]}
CAT_OF = {n: c for c, v in CAT.items() for n in v}
NO_TIME = {"hikari"}  # row order only


def late(cfg, net):
    """For dev_fit and dev_eval: True for flows after the 60% time quantile of their own class (both subsets pooled)."""
    d = {s: load_split(cfg, net, s, with_x=False) for s in ("dev_fit", "dev_eval")}
    name = {s: np.array(v["a_names"])[v["a"]] for s, v in d.items()}
    out = {s: np.zeros(len(v["t"]), bool) for s, v in d.items()}
    for c in np.unique(np.concatenate(list(name.values()))):
        cut = np.quantile(np.concatenate([d[s]["t"][name[s] == c] for s in d]), 0.6)
        for s in d:
            m = name[s] == c
            out[s][m] = d[s]["t"][m] > cut
    return out
