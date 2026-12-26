"""Freeze the LOSO ranking for networks not yet downloaded (the analysis plan).

The four CICFlowMeter-style networks are the sources; each is held out once, models trained on the other three (stored runs).
    python -m tools.c2_confirm_freeze   -> c2/phase9/frozen_loso.json
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.c2_n5_report import FAMS, IDS, View

OUT = Path("c2/phase9")
OUT.mkdir(parents=True, exist_ok=True)
res = {}
for s in range(3):
    v = View(f"ext_s{s}", "ext")
    tr = {n: tuple(sorted(m for m in v.nets if m != n)) for n in v.nets}
    blocks = np.nanmean([np.concatenate([np.array(v.R[(i, tr[n])]["blocks"][n], float) for n in v.nets]) for i in IDS], axis=1)
    whole = np.mean([np.asarray(v.score(tr[n], n, "dev"), float) for n in v.nets], axis=0)
    for how, L in (("blocks", blocks), ("whole", whole)):
        assert L.shape == (200,) and np.isfinite(L).all()
        o = np.argsort(-L, kind="stable")
        res[f"{how}/{s}"] = {"score": L.tolist(), "top10": [IDS[k] for k in o[:10]]}
        print(how, s, res[f"{how}/{s}"]["top10"])
txt = json.dumps(res, indent=1)
(OUT / "frozen_loso.json").write_text(txt, newline="\n")
print("sha256", hashlib.sha256(txt.encode()).hexdigest())
