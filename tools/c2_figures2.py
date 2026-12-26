"""Figures of the rewritten paper (static PDFs).   python -m tools.c2_figures2 [--png DIR]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.c2_figures import BLUE, GRID, INK, INK2, ORANGE, plt

OUT = Path("paper/figs")
plt.rcParams["axes.axisbelow"] = True
NAME = {"insdn": "InSDN", "usb": "USB-IDS-1", "hikari": "HIKARI-2021", "unsw": "UNSW-NB15", "ton": "ToN-IoT", "cic17": "CIC-IDS2017",
        "bot": "BoT-IoT", "cic18": "CSE-CIC-IDS2018"}
ORDER = ["insdn", "usb", "hikari", "unsw", "ton", "cic17"]
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731


def results():
    a, b = J("c2/phase6/results.json")["rho"], J("c2/phase5/results.json")["E4"]
    r = {T: {"P2": [a[T][f"p2_s{s}"] for s in range(3)], "orig": a[T]["orig_s0"]} for T in ("insdn", "usb", "hikari", "cic17")}
    r.update({T: {"P2": [b[T][f"P2 s{s}"] for s in range(3)], "orig": b[T]["orig s0"]} for T in ("unsw", "ton")})
    return r


def save(fig, name, png):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    if png:
        fig.savefig(Path(png) / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def ygrid(ax):
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=INK2, lw=0.9)


def fig_rho(r, png):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, key, lab in zip(axs, ("rho", "rho_auc"), ("(a) partial AUC, FPR $\\leq$ 1%", "(b) ROC-AUC")):
        for i, T in enumerate(ORDER):
            for s, v in enumerate(r[T]["P2"]):
                y, (m, lo, hi) = -i + 0.24 * (1 - s), v[key]
                ok = v["ok"] or key == "rho_auc"
                ax.plot([lo, hi], [y, y], color=BLUE if ok else INK2, lw=1.5, alpha=1 if ok else .55, solid_capstyle="round")
                ax.plot(m, y, "o", ms=5, mfc=BLUE if ok else "white", mec="white" if ok else INK2, mew=0.8 if ok else 1.1, zorder=3)
        ygrid(ax)
        ax.set_xlim(-0.65, 0.65)
        ax.set_title(lab, color=INK)
        ax.set_xlabel("Spearman $\\rho$ (source validation, target)")
    axs[0].set_yticks([-i for i in range(6)], [NAME[T] for T in ORDER])
    axs[0].tick_params(axis="y", labelcolor=INK)
    h = [plt.Line2D([], [], marker="o", ls="-", color=BLUE, mec="white", ms=5.5, lw=1.5), plt.Line2D([], [], marker="o", ls="-", color=INK2, mfc="white", ms=5, lw=1.5)]
    fig.legend(h, ["spread criterion met", "target spread below 0.01: inconclusive"], loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_rho_networks", png)


def fig_scatter(n, r, png):
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.45))
    for ax, T in zip(axs, ("insdn", "usb", "cic17")):
        d = n["scatter"][T]
        x, y = np.array(d["loso"]), np.array(d["target"])
        top = np.zeros(len(x), bool)
        top[np.argsort(-x, kind="stable")[:10]] = True
        ax.scatter(x[~top], y[~top], s=13, color=BLUE, alpha=.55, linewidths=0, label="other configurations")
        ax.scatter(x[top], y[top], s=24, color=ORANGE, edgecolors="white", linewidths=.8, zorder=3, label="ten best by source validation")
        ax.axhline(y.mean(), color=INK2, lw=.9, ls=(0, (4, 3)), label="mean of all 200")
        ax.set_title(f"{NAME[T]}, $\\rho$ = ${r[T]['P2'][0]['rho'][0]:+.2f}$", color=INK)
        ax.set_xlabel("source validation, mean TPR (%)")
        ax.set_ylim(bottom=min(-1, -0.03 * y.max()))
    axs[0].set_ylabel("target, mean TPR (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig_scatter_networks", png)


def fig_units(nn, ne, png):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    U = {**nn["units"], **ne["units"]}
    for i, T in enumerate(ORDER):
        sh = {k: np.mean([U[T][s]["share"][k] for s in "012"]) for k in U[T]["0"]["share"]}
        k = max(sh, key=sh.get)
        a.barh(-i, 100, color=GRID, height=.56)
        a.barh(-i, 100 * sh[k], color=BLUE, height=.56)
        a.text(3, -i, f"{NAME[k]}, {100 * sh[k]:.0f}%", va="center", color="white", fontsize=7)
    a.set_yticks([-i for i in range(6)], [NAME[T] for T in ORDER])
    a.tick_params(axis="y", length=0, labelcolor=INK)
    a.grid(axis="y", visible=False)
    a.set_xlim(0, 100)
    a.set_xlabel("share of score variance (%)")
    a.set_title("(a) held-out network behind the source score", color=INK)
    P = {}
    for T in ORDER:
        for v in U[T]["0"]["same_model"]:
            P.setdefault(frozenset((T, v)), [U[T][s]["same_model"][v] for s in "012"])
    P = sorted(P.items(), key=lambda q: -np.mean(q[1]))
    for i, (k, v) in enumerate(P):
        b.plot(v, [-i] * 3, "o", ms=5.5, color=BLUE, mec="white", mew=.8)
    ygrid(b)
    b.set_yticks([-i for i in range(len(P))], [" / ".join(NAME[t] for t in ORDER if t in k) for k, _ in P], fontsize=7)
    b.tick_params(axis="y", labelcolor=INK)
    b.set_xlim(-1, 1)
    b.set_xlabel("Spearman $\\rho$, same model on two networks")
    b.set_title("(b) one model, two unseen networks", color=INK)
    fig.tight_layout()
    save(fig, "fig_units", png)
    return {" / ".join(sorted(k)): v for k, v in P}


def fig_dedup(r, png):
    fig, ax = plt.subplots(figsize=(4.7, 2.7))
    for i, T in enumerate(ORDER):
        for d, c, dy in ((r[T]["orig"], ORANGE, .15), (r[T]["P2"][0], BLUE, -.15)):
            m, lo, hi = d["rho"]
            ax.plot([lo, hi], [-i + dy] * 2, color=c, lw=1.5, solid_capstyle="round")
            ax.plot(m, -i + dy, "o", ms=5.5, mfc=c if d["ok"] else "white", mec="white" if d["ok"] else c, mew=.8 if d["ok"] else 1.2, zorder=3)
    ygrid(ax)
    ax.set_yticks([-i for i in range(6)], [NAME[T] for T in ORDER])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(-.7, .6)
    ax.set_xlabel("Spearman $\\rho$ (source validation, target), FPR $\\leq$ 1%")
    h = [plt.Line2D([], [], marker="o", color=ORANGE, mec="white", ms=6), plt.Line2D([], [], marker="o", color=BLUE, mec="white", ms=6), plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=5.5)]
    fig.legend(h, ["flows as distributed", "duplicates removed", "spread below 0.01"], loc="lower center", ncol=3, bbox_to_anchor=(.55, -.04), handletextpad=.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, .06, 1, 1))
    save(fig, "fig_dedup", png)


def fig_labels(png):
    E = J("c2/phase5/results_e2e5.json")["E5"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    K = [10, 30, 100]
    for ax, T in zip(axs, ("unsw", "ton")):
        for nb, ls in ((100, "-"), (2000, (0, (4, 2)))):
            c = [E[T][f"a/{k}/{nb}"] for k in K]
            tr = np.array([[q["train"][m] for m in ("lgbm", "rf", "et", "lr")] for q in c])
            if nb == 100:
                ax.fill_between(K, tr.min(1), tr.max(1), color=BLUE, alpha=.14, lw=0)
            ax.plot(K, tr.mean(1), color=BLUE, lw=2, ls=ls, marker="o", ms=4.5, mec="white", mew=.7)
            ax.plot(K, [q["sel"]["pauc1"] for q in c], color=ORANGE, lw=2, ls=ls, marker="s", ms=4.5, mec="white", mew=.7)
        ce = E[T]["a/10/100"]["ceiling"]
        ax.axhline(ce, color=INK2, lw=.9, ls=(0, (1, 2)))
        ax.text(10, ce, "best of the 200", va="bottom", fontsize=6.8, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks(K, [str(k) for k in K])
        ax.minorticks_off()
        ax.set_title(NAME[T], color=INK)
        ax.set_xlabel("labelled target attacks $k$")
        ax.set_ylim(0, 102 if T == "unsw" else 30)
    axs[0].set_ylabel("mean TPR, FPR 0\u20131% (%)")
    h = [plt.Line2D([], [], color=BLUE, lw=2, marker="o", mec="white"), plt.Line2D([], [], color=ORANGE, lw=2, marker="s", mec="white"),
         plt.Line2D([], [], color=INK2, lw=1.4), plt.Line2D([], [], color=INK2, lw=1.4, ls=(0, (4, 2)))]
    fig.legend(h, ["train on the labels", "select with the labels", "100 benign labels", "2,000 benign labels"], loc="lower center", ncol=4, bbox_to_anchor=(.5, -.05), columnspacing=1.3)
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, "fig_labels", png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--png")
    a = ap.parse_args()
    if a.png:
        Path(a.png).mkdir(parents=True, exist_ok=True)
    r, nn, ne = results(), J("c2/paper/numbers_nf.json"), J("c2/paper/numbers_ext.json")
    fig_rho(r, a.png)
    fig_scatter(ne, r, a.png)
    print(json.dumps(fig_units(nn, ne, a.png)))
    fig_dedup(r, a.png)
    fig_labels(a.png)
    for T in ORDER:
        print(T, "rhoAUC", [[round(z, 2) for z in v["rho_auc"]] for v in r[T]["P2"]], "delta", [[round(z, 2) for z in v["delta"]] for v in r[T]["P2"]], "spread", [round(v["spread"], 3) for v in r[T]["P2"]], round(r[T]["orig"]["spread"], 3))
