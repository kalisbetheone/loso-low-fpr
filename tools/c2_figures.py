"""Figures for the C2 paper (static PDFs, light background).

    python -m tools.c2_figures [--dir c2/phase2] [--out paper/figs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from tools.c2_check import configs  # noqa: E402
from tools.c2_phase2 import load_rows, table, tpr_of  # noqa: E402
from lono.common import load_exp  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = {"unsw": "UNSW-NB15", "ton": "ToN-IoT", "bot": "BoT-IoT", "cic18": "CSE-CIC-IDS2018"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
})


def fig_scatter(tabs, out):
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.0))
    for r, T in enumerate(["unsw", "ton"]):
        t = tabs[T]
        for c, (sx, sy, lab) in enumerate([("loso", "target", "pAUC at FPR$\\leq$1%"),
                                            ("loso_auc", "target_auc", "ROC-AUC")]):
            ax = axs[r, c]
            x = np.array([v[sx] for v in t]); y = np.array([v[sy] for v in t])
            top = set(np.argsort(-x)[:10])  # top-10 by source validation on the same metric
            rest = [i for i in range(len(t)) if i not in top]
            ax.scatter(x[rest], y[rest], s=14, color=BLUE, alpha=0.55, linewidths=0, label="other configurations")
            ti = sorted(top)
            ax.scatter(x[ti], y[ti], s=22, color=ORANGE, edgecolors="white", linewidths=0.8,
                       label="top-10 by source validation (same metric)", zorder=3)
            rho = stats.spearmanr(x, y).correlation
            ax.set_title(f"{NAME[T]}, {lab}: Spearman $\\rho$ = {rho:+.2f}", color=INK)
            ax.set_xlabel(f"source LOSO {lab}")
            ax.set_ylabel(f"target {lab}")
            if c == 1:
                ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
                ax.text(ax.get_xlim()[1], 0.5, " chance", va="bottom", ha="right", color=INK2, fontsize=7)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_budget(rep, out):
    ks = [10, 30, 100, 300, 1000]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, T in zip(axs, ["unsw", "ton"]):
        b = rep["B"][T]
        m = [tpr_of(b["k"][str(k)][0]) * 100 for k in ks]
        lo = [tpr_of(b["k"][str(k)][1]) * 100 for k in ks]
        hi = [tpr_of(b["k"][str(k)][2]) * 100 for k in ks]
        ax.fill_between(ks, lo, hi, color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(ks, m, color=BLUE, lw=2, marker="o", ms=4, label="select on k labelled target attacks")
        for v, txt, ls in [(b["oracle"], "oracle", (0, (1, 2))), (b["random"], "random choice", (0, (4, 3))),
                           (b["source_top1"], "source-selected", "-")]:
            yv = tpr_of(v) * 100
            ax.axhline(yv, color=ORANGE if txt == "source-selected" else INK2, lw=1.2 if txt == "source-selected" else 0.9, ls=ls)
            if txt == "source-selected":
                ax.text(10, yv - 0.8, txt, ha="left", va="top", fontsize=7, color=INK)
            else:
                ax.text(1000, yv + 0.6, txt, ha="right", va="bottom", fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("labelled target attacks $k$ (with $10k$ benign)")
        ax.set_title(NAME[T], color=INK)
    axs[0].set_ylabel("target TPR at FPR$\\leq$1% (%)")
    axs[0].set_ylim(-3.5, 33)
    fig.tight_layout()
    fig.savefig(out / "fig_budget.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_quartile(tabs, out):
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for T, col in [("unsw", BLUE), ("ton", ORANGE)]:
        t = tabs[T]
        lo = np.array([x["loso"] for x in t]); tg = np.array([x["target"] for x in t])
        q = np.digitize(lo, np.quantile(lo, [0.25, 0.5, 0.75]))
        ys = [tpr_of(tg[q == i].mean()) * 100 for i in range(4)]
        ax.plot([1, 2, 3, 4], ys, color=col, lw=2, marker="o", ms=4)
        ax.text(4.08, ys[-1], NAME[T], va="center", fontsize=7, color=INK)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"])
    ax.set_xlim(0.8, 4.9)
    ax.set_xlabel("quartile of source LOSO pAUC")
    ax.set_ylabel("target TPR at FPR$\\leq$1% (%)")
    fig.tight_layout()
    fig.savefig(out / "fig_quartile.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_rho_alpha(b2, out):
    """rho(LOSO pAUC@a, target pAUC@a) against the FPR budget a (phase 3, B2a)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for T, col in [("unsw", BLUE), ("ton", ORANGE)]:
        rows = b2[T]["rho_alpha"]
        a = np.array([r["alpha"] for r in rows]) * 100
        r = np.array([r["rho"] for r in rows]); lo = np.array([x["lo"] for x in rows]); hi = np.array([x["hi"] for x in rows])
        ax.fill_between(a, lo, hi, color=col, alpha=0.15, linewidth=0)
        ax.plot(a, r, color=col, lw=2, marker="o", ms=3.5)
        ax.text(a[-1] * 1.15, r[-1], NAME[T], va="center", fontsize=7, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1%", "1%", "10%", "100%\n(ROC-AUC)"])
    ax.set_xlim(0.08, 400)
    ax.set_xlabel("FPR budget $a$ of the partial AUC (source and target)")
    ax.set_ylabel("Spearman $\\rho$(source, target)")
    fig.tight_layout()
    fig.savefig(out / "fig_rho_alpha.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_budget_temporal(b1, out):
    """Label budget with time-ordered labels (phase 3, A4 + B1)."""
    ks = [10, 30, 100, 300, 1000]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, T in zip(axs, ["unsw", "ton"]):
        cells = {k: b1["cells"].get(f"{T}|temporal|{k}") for k in ks}
        kk = [k for k in ks if cells[k]]
        def line(f):
            return [tpr_of(f(cells[k])) * 100 for k in kk]
        ax.plot(kk, line(lambda c: c["select"]), color=BLUE, lw=2, marker="o", ms=4,
                label="select among 200 source-trained configurations")
        lo = line(lambda c: min(c["train"][m] for m in ["lgbm", "rf", "et", "lr"]))
        hi = line(lambda c: max(c["train"][m] for m in ["lgbm", "rf", "et", "lr"]))
        ax.fill_between(kk, lo, hi, color=ORANGE, alpha=0.25, lw=0,
                        label="train on the labelled target flows only (range over 4 models)")
        ax.plot(kk, line(lambda c: c["train"]["lgbm"]), color=ORANGE, lw=2, marker="s", ms=4,
                label="train on the labelled target flows only (LightGBM)")
        ax.plot(kk, line(lambda c: c["train"]["pooled"]), color=AQUA, lw=2, marker="^", ms=4,
                label="train on sources + labelled target flows (LightGBM)")
        c0 = cells[kk[0]]
        for v, txt, ls, ha, dy in [(c0["oracle"], "best of 200 configurations", (0, (1, 2)), "right", 1.5),
                                   (c0["random"], "random configuration", (0, (4, 3)), "right", 1.5),
                                   (c0["source"], "source-selected", "-", "left", 1.5)]:
            if v is None:
                continue
            yv = tpr_of(v) * 100
            ax.axhline(yv, color=INK2, lw=0.9, ls=ls)
            if ax is axs[0]:
                ax.text(kk[-1] if ha == "right" else kk[0], yv + dy, txt, ha=ha, va="bottom", fontsize=6.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks(kk); ax.set_xticklabels([str(k) for k in kk])
        ax.set_xlabel("labelled target attacks $k$ (plus $10\\times k$ benign)")
        ax.set_title(NAME[T], color=INK)
    axs[0].set_ylabel("mean TPR, FPR 0-1%, later 80% (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(out / "fig_budget.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_thresholds(out, a=0.01, pi=0.01):
    """Target FPR/TPR per configuration at an intended FPR a: source threshold vs unlabelled-target quantile."""
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
    for ax, T in zip(axs, ["unsw", "ton"]):
        d = np.load(f"c2/phase3/b2c_percfg_{T}.npz")
        o = np.argsort(-d["loso"], kind="stable")
        top, best = o[:10], int(np.argmax(d["target"]))
        for r, col, lab in [("source", BLUE, "threshold from benign source flows"),
                            (f"unlab pi={pi:g}", ORANGE, f"threshold from unlabelled target traffic ($\\pi$={100 * pi:g}%)")]:
            f = np.maximum(d[f"fpr|{r}|{a}"], 1e-4) * 100
            t = d[f"tpr|{r}|{a}"] * 100
            ax.scatter(f, t, s=9, color=col, alpha=0.45, lw=0, label=lab + ", 200 configurations")
            ax.scatter(f[top], t[top], s=22, facecolor=col, edgecolor=INK, lw=0.7)
            ax.scatter(f[best], t[best], s=60, marker="*", color=col, edgecolor=INK, lw=0.6)
        ax.axvline(100 * a, color=INK2, lw=0.9, ls=(0, (4, 3)))
        ax.text(100 * a * 1.08, 97, "intended FPR", fontsize=6.5, color=INK2, va="top")
        ax.set_xscale("log")
        ax.set_xlim(0.01, 100)
        ax.set_xticks([0.01, 0.1, 1, 10, 100]); ax.set_xticklabels(["$\\leq$0.01", "0.1", "1", "10", "100"])
        ax.set_ylim(-3, 100)
        ax.set_xlabel("false-positive rate on the target (%)")
        ax.set_title(NAME[T], color=INK)
    axs[0].set_ylabel("detection rate on the target (%)")
    h, l = axs[0].get_legend_handles_labels()
    h += [plt.scatter([], [], s=22, facecolor="white", edgecolor=INK, lw=0.7),
          plt.scatter([], [], s=60, marker="*", facecolor="white", edgecolor=INK, lw=0.6)]
    l += ["ringed: top-10 by source validation", "star: best configuration on the target"]
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(out / "fig_thresholds.pdf", bbox_inches="tight")
    plt.close(fig)


FAM = [("lgbm", "LightGBM"), ("rf", "random forest"), ("et", "extra trees"), ("lr", "logistic regr."), ("mlp", "MLP")]


def fig_families(a_res, out):
    """Per-family rho with CI (top) and family means on sources vs target (bottom)."""
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.9), gridspec_kw={"height_ratios": [1.15, 1]})
    for c, T in enumerate(["unsw", "ton"]):
        A = a_res[T]["A2"]
        ax = axs[0, c]
        rows = [(lab, *A["per_family"][k]) for k, lab in FAM]
        rows += [("pooled within families", A["within_rho"], A["within_lo"], A["within_hi"]),
                 ("20 per family", A["balanced_mean"], A["balanced_lo"], A["balanced_hi"])]
        ys = np.arange(len(rows))[::-1].astype(float)
        ys[-2:] -= 0.5
        for y, (lab, r, lo, hi) in zip(ys, rows):
            neg = hi is not None and hi == hi and hi < 0
            col = BLUE if neg else INK2
            ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(r, y, "o", color=col, ms=5 if lab in dict(FAM).values() else 5.5,
                    mfc=col if lab in dict(FAM).values() else "white", mew=1.2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.axhline(ys[-2] + 0.75, color=GRID, lw=0.8)
        ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows] if c == 0 else [])
        ax.set_xlim(-1, 1)
        ax.set_xlabel("$\\rho$(source validation, target), 95% CI")
        ax.set_title(NAME[T], color=INK)
        ax.grid(axis="y", visible=False)
        ax = axs[1, c]
        xs = [tpr_of(A["family_means_src"][k]) * 100 for k, _ in FAM]
        yv = [tpr_of(A["family_means_tgt"][k]) * 100 for k, _ in FAM]
        ax.scatter(xs, yv, s=28, color=INK, zorder=3)
        off = {("unsw", "lgbm"): (-8, 10, "right"), ("unsw", "rf"): (6, 12, "left"), ("unsw", "lr"): (-8, -12, "right"),
               ("ton", "rf"): (0, -11, "center"), ("ton", "lgbm"): (0, 6, "center")}
        for (k, lab), x, y in zip(FAM, xs, yv):
            dx, dy, ha = off.get((T, k), (5, 3, "left"))
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=INK, ha=ha,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5) if (T, k) in off else None)
        ax.set_xlabel("family mean on the sources (%)")
        if c == 0:
            ax.set_ylabel("family mean on the target (%)")
        ax.text(0.99, 0.97, "mean TPR over FPR 0-1%", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
        lo_ = min(xs + yv); hi_ = max(xs + yv)
        ax.set_xlim(min(xs) - 1.0, max(xs) + 1.8)
        ax.set_ylim(min(yv) - 1, max(yv) + 2)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(out / "fig_families.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_rf_depth(r3, out):
    """Random-forest depth on ToN-IoT, other hyperparameters held fixed (one thin line per combination)."""
    D = ["4", "8", "16", "None"]
    d = r3["rf_depth"]["ton"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, j, lab in [(axs[0], 0, "source validation (LOSO)"), (axs[1], 1, "target (ToN-IoT)")]:
        allv = []
        for combo, v in sorted(d.items()):
            xs = [i for i, k in enumerate(D) if k in v]
            ys = [100 * v[D[i]][j] for i in xs]
            if len(xs) >= 2:
                ax.plot(xs, ys, color=INK2, lw=0.8, alpha=0.6, marker="o", ms=2.5)
            allv.append({D[i]: 100 * v[D[i]][j] for i in xs})
        m = [np.mean([a[k] for a in allv if k in a]) for k in D]
        ax.plot(range(4), m, color=BLUE if j == 0 else ORANGE, lw=2.2, marker="o", ms=4, label="mean over combinations")
        ax.set_xticks(range(4)); ax.set_xticklabels(["4", "8", "16", "none"])
        ax.set_xlabel("maximum tree depth")
        ax.set_title(lab, color=INK)
    axs[0].set_ylabel("mean TPR, FPR 0-1% (%)")
    fig.tight_layout()
    fig.savefig(out / "fig_rf_depth.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="c2/phase2")
    ap.add_argument("--out", default="paper/figs")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = Path(a.dir)
    nets = list(load_exp()["networks"])
    R = load_rows(d / "raw.jsonl")
    tabs = {T: table(R, configs(), nets, T) for T in nets}
    rep = json.loads((d / "phase2_results.json").read_text())
    fig_scatter(tabs, out)
    p3 = Path("c2/phase3")
    if (p3 / "b1_results.json").exists():
        fig_budget_temporal(json.loads((p3 / "b1_results.json").read_text()), out)
    else:
        fig_budget(rep, out)
    if (p3 / "b2_results.json").exists():
        fig_rho_alpha(json.loads((p3 / "b2_results.json").read_text()), out)
    fig_quartile(tabs, out)
    if (p3 / "b2c_percfg_unsw.npz").exists():
        fig_thresholds(out)
    if (p3 / "r3_results.json").exists():
        fig_rf_depth(json.loads((p3 / "r3_results.json").read_text()), out)
    if (p3 / "a_results.json").exists():
        fig_families(json.loads((p3 / "a_results.json").read_text()), out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
