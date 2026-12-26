"""Post hoc ceiling: extra trees trained on a network's own dev_fit part, tested on its test part (P2, three seeds), for all nine targets.

    python -m tools.c2_within   -> c2/phase9/within.json
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

import tools.c2_check as C
import tools.c2_e_run as E
from lono.common import load_exp
from lono.features import feature_names
from tools.c2_audit2 import low_priority
from tools.c2_phase2 import fast_pauc, tpr_of
from tools.c2_rerun import _test_rows_seeded

NETS = [("cic17", "external", 6), ("hikari", "external", 6), ("insdn", "external", 6), ("usb", "external", 6), ("unsw", "experiment", 5),
        ("ton", "experiment", 5), ("cupid", "confirm", 9), ("rosids", "confirm", 9), ("lspr6", "confirm", 9)]


def one(a):
    net, conf, ph = a
    cfg, out = load_exp(f"configs/{conf}.yaml"), []
    E.MASKS, n = Path(f"c2/phase{ph}/masks"), len(feature_names(cfg.get("include_ttl", False)))
    X, y, t = C._load(cfg, net, "dev_fit", n)
    r = E.protocol_rows(net, "dev_fit", y, t, "P2")
    for s in range(3):
        base = (_test_rows_seeded(s) if s else C.test_rows)(cfg, net)
        Z, yz, tz = C._load(cfg, net, "test", n, base)
        k = E.protocol_rows(net, "test", yz, tz, "P2", base)
        m = ExtraTreesClassifier(200, n_jobs=1, random_state=s).fit(X[r], y[r])
        out.append(100 * float(tpr_of(fast_pauc(yz[k].astype(int), m.predict_proba(Z[k])[:, 1]))))
    return net, out


if __name__ == "__main__":
    with ProcessPoolExecutor(3, initializer=low_priority) as ex:
        res = dict(ex.map(one, NETS))
    Path("c2/phase9/within.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, np.round(v, 1))
