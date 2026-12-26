"""Figures and tables of paper/manuscript.md from the stored results only. Figures have their printed size: one column 3.5 in, two columns 7.2 in.

    python -m tools.c2_paper5   -> paper/figs/f*.png; refreshes the blocks between <!-- table:NAME --> and <!-- /table --> in the manuscript
"""
import json
import re
from pathlib import Path

import matplotlib.patches as mp
import numpy as np
from scipy.stats import spearmanr

from tools.c2_check import configs
from tools.c2_figures import BLUE, GRID, INK, INK2, ORANGE, plt
from tools.c2_figures2 import results

plt.rcParams.update({"font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})  # the font of the text

P, OUT, MS = Path("c2/phase9"), Path("paper/figs"), Path("paper/manuscript.md")
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
OLD, NEW = ["cic17", "insdn", "usb", "hikari", "unsw", "ton"], ["cupid", "rosids", "lspr6"]
NAME = {"cic17": "CIC-IDS2017", "insdn": "InSDN", "usb": "USB-IDS-1", "hikari": "HIKARI-2021", "unsw": "UNSW-NB15", "ton": "ToN-IoT",
        "cupid": "CUPID", "rosids": "ROSIDS23", "lspr6": "LSPR23-IPv6", "bot": "BoT-IoT", "cic18": "CSE-CIC-IDS2018"}
FN = {"lgbm": "LightGBM", "rf": "random forest", "et": "extra trees", "lr": "logistic regression", "mlp": "MLP"}
CH = ["blocks", "rank", "z", "whole", "wrank", "wz", "equal_families"]
LS = np.load(P / "pool_input.npz")
gap, fam, spread, paired = J(P / "gap.json"), J(P / "family.json"), Path("c2/phase8/choice_spread.md").read_text(), J("c2/phase8/choice_paired.json")
CHO = {m[0]: eval(m[1]) for m in re.findall(r"^(\w+) (\{.*\})$", spread, re.M)}  # noqa: S307  our own file
curve, pool = J(P / "curve.json"), J(P / "pool.json")
pool |= {f"nolen_{k}": v for k, v in J(P / "nolen.json")["res"].items()}
HOW = {"blocks": "blocks: raw", "rank": "blocks: ranks", "z": "blocks: z-scores", "whole": "whole: raw", "wrank": "whole: ranks", "wz": "whole: z-scores"}
SHAPE = {"blocks": ("o", BLUE), "rank": ("^", BLUE), "z": ("v", BLUE), "whole": ("o", ORANGE), "wrank": ("^", ORANGE), "wz": ("v", ORANGE)}
LONG = {"blocks": "time blocks, raw", "rank": "time blocks, ranks", "z": "time blocks, z-scores", "whole": "whole network, raw", "wrank": "whole network, ranks", "wz": "whole network, z-scores"}
POOL = ("each", "mean")
def rho3(T, c):
    """Mean over seeds of rho (LOSO score, target detection)."""
    return np.mean(CHO[T][c]) if c == "equal_families" else np.mean([spearmanr(LS[f"L/{T}/{c}"][s], LS[f"t/{T}"][s])[0] for s in range(3)])


sg = lambda v: f"{v:+.2f}".replace("-", "−")  # noqa: E731
f1 = lambda v: f"{abs(v) if abs(v) < .05 else v:.1f}"  # noqa: E731


def pv(p):
    return "<0.001" if p < .0005 else f"{p:.3f}" if p < .1 else f"{p:.2f}"


def save(fig, n):
    fig.savefig(OUT / f"{n}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{n}.pdf", bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def rows(ax, names):
    ax.set_yticks([-i for i in range(len(names))], [NAME[t] for t in names])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="y", visible=False)


def fig_protocol():
    SRC, SRC_D, TGT, TGT_D, LINE, PANEL = "#cfe1f7", "#2a78d6", "#fbd9c4", "#c9541a", "#b9c0c9", "#f5f7f9"
    fig = plt.figure(figsize=(7.2, 3.85))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 144)
    ax.set_ylim(2, 79)
    def box(x, y, w, h, fc="white", ec=LINE, lw=.8, r=1, z=2):
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))
    def text(x, y, s, size=8, color=INK, ha="left", va="center", **k):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=6, linespacing=1.2, **k)
    def path(*p):
        ax.plot(*zip(*p[:-1]), color=INK2, lw=1, solid_joinstyle="miter", solid_capstyle="projecting", zorder=3)
        ax.annotate("", p[-1], p[-2], arrowprops={"arrowstyle": "-|>,head_width=.17,head_length=.34", "color": INK2, "lw": 1, "shrinkA": 0, "shrinkB": 0}, zorder=3)
    def cell(x, y, used, w=4.6, h=2.9):
        fc, ec = {"train": (SRC, SRC_D), "score": (SRC_D, SRC_D), "target": (TGT_D, TGT_D)}[used]
        box(x, y, w, h, fc, ec, .7, .5, 4)
    # upper panel
    box(.5, 28.5, 143, 50, PANEL, "none", 0, 1.5, 0)
    text(3, 75.6, "Protocol for one target network", 9, weight="bold")
    text(141, 75.6, "repeated for nine targets and three seeds", 8, INK2, "right", style="italic")
    # networks
    text(3, 70, "Networks", 8.5, weight="bold")
    text(3, 66.6, "one feature family, unique flows", 7.5, INK2)
    for i in range(3):
        box(3, 58.4 - 6.2 * i, 27, 5, SRC, SRC_D)
        text(16.5, 60.8 - 6.2 * i, f"source {i + 1}", ha="center")
    text(16.5, 43.2, "3 or 4 labelled sources", 7.5, INK2, "center")
    box(3, 32.4, 27, 5.6, TGT, TGT_D)
    text(16.5, 35.1, "target $T$", ha="center")
    # configurations
    for d in (1.6, .8, 0):
        box(38 + d, 44 + d, 27, 22, "white", LINE)
    text(51.5, 63.2, "200 configurations", 8.5, ha="center", weight="bold")
    for i, ((c, m, n), k) in enumerate(zip(FC.values(), (80, 40, 20, 20, 40))):
        y = 59.4 - 3.2 * i
        ax.scatter(41, y, s=20, marker=m, color=c, linewidths=1.1 if m == "x" else 0, zorder=6)
        text(43.4, y, n, 7.5)
        text(63.2, y, str(k), 7.5, INK2, "right")
    # LOSO score
    box(73, 51.5, 38, 19.5)
    text(75, 68.2, "LOSO score", 8.5, weight="bold")
    for r in range(3):
        for q in range(3):
            cell(75 + 5.1 * q, 62 - 3.5 * r, "score" if q == r else "train")
    text(92.5, 60.2, "train on the others,\nscore the held-out\nsource, combine", 7.5)
    # target detection
    box(73, 30, 38, 19)
    text(75, 46.2, "Target detection", 8.5, weight="bold")
    text(109.4, 46.2, "FPR 0–1%", 7.5, INK2, "right")
    for q in range(3):
        cell(75 + 5.1 * q, 40.4, "train")
    path((82.4, 39.9), (82.4, 37.2))
    cell(80.1, 33.8, "target")
    text(92.5, 38.6, "train on all sources,\nscore $T$; its labels are\nused only here", 7.5)
    # comparison
    box(120, 36, 21.5, 29)
    text(130.75, 62.2, "Comparison", 8.5, ha="center", weight="bold")
    ax.plot([124.3, 124.3, 139], [58.6, 45.4, 45.4], color=INK2, lw=.8, zorder=4)
    P = [(126, 48), (127, 53), (128, 50), (128.6, 56), (130, 47.4), (130.6, 52), (131.6, 55), (132.4, 49.2), (133.6, 51.6), (134, 47)]
    ax.scatter(*zip(*P), s=9, color="#9aa3ad", linewidths=0, zorder=5)
    B = [(135.6, 53.4), (136.6, 49), (137.6, 56)]
    ax.scatter(*zip(*B), s=9, color=INK, linewidths=0, zorder=5)
    ax.scatter(*zip(*B), s=34, facecolors="none", edgecolors=INK, linewidths=.8, zorder=5)
    text(131.6, 43.6, "LOSO score", 7, INK2, "center")
    text(122.6, 52, "target detection", 7, INK2, "center", rotation=90)
    text(130.75, 39.4, "rank correlation and\nten best by LOSO", 7.5, ha="center")
    # connectors
    path((30, 55.3), (38, 55.3))
    path((30, 35.2), (73, 35.2))
    ax.plot([66.6, 69.3], [55.3, 55.3], color=INK2, lw=1, zorder=3)
    path((69.3, 55.3), (69.3, 61.2), (73, 61.2))
    path((69.3, 55.3), (69.3, 42), (73, 42))
    path((111, 61.2), (115.5, 61.2), (115.5, 53.5), (120, 53.5))
    path((111, 40), (115.5, 40), (115.5, 47.5), (120, 47.5))
    # lower panel
    box(.5, 2.5, 143, 22.5, PANEL, "none", 0, 1.5, 0)
    path((130.75, 36), (130.75, 25))
    text(3, 22, "Analyses", 9, weight="bold")
    for i, (h, t, q) in enumerate((("Correlation", "averages of the scores,\nFPR limits, duplicates", "RQ1"), ("Selected configurations", "families, single sources,\ntwelve averages, features", "RQ2"),
                                      ("Check with fixed rules", "three new networks", "RQ2"), ("Gaps", "selection gap and\ntransfer gap", "RQ3"), ("Thresholds", "from sources or from\nunlabelled traffic", "RQ4"))):
        x = 3 + 27.9 * i
        box(x, 4.6, 26.4, 14.8)
        text(x + 2, 16.4, h, 8.5, weight="bold")
        text(x + 2, 13.9, t, 7.5, va="top")
        box(x + 2, 5.5, 6.2, 3.2, "#e6e9ed", "none", 0, .8, 3)
        text(x + 5.1, 7.0, q, 7, INK, "center")
    save(fig, "f1_protocol")


def fig_choices():
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    for i, T in enumerate(OLD):
        v = {c: rho3(T, c) for c in CH}
        ax.plot([min(v.values()), max(v.values())], [-i, -i], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        for c in reversed(CH):
            m, col = SHAPE.get(c, ("s", INK2))
            dy = .17 if col == BLUE else -.17 if col == ORANGE else 0
            ax.scatter(v[c], -i + dy, marker=m, s=38, facecolor=col, edgecolor="white", linewidth=.8, zorder=4)
    rows(ax, OLD)
    ax.axvline(0, color=INK2, lw=.9)
    ax.set_xlim(-.6, .6)
    ax.set_xlabel("Spearman $\\rho$, mean of three seeds")
    L = plt.Line2D
    fig.legend([L([], [], marker=m, ls="", mfc=c, mec="white", ms=7) for m, c in SHAPE.values()] + [L([], [], marker="s", ls="", mfc=INK2, mec="white", ms=7)],
               list(LONG.values()) + ["time blocks, families weighted equally"], loc="upper center", ncol=2, bbox_to_anchor=(.38, -.06), handletextpad=.2, columnspacing=1, fontsize=7.5)
    save(fig, "f2_choices")


def fig_dedup():
    r = results()
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    for i, T in enumerate(OLD):
        for d, c, dy in ((r[T]["orig"], ORANGE, .16), (r[T]["P2"][0], BLUE, -.16)):
            m, lo, hi = d["rho"]
            ax.plot([lo, hi], [-i + dy] * 2, color=c, lw=1.6, solid_capstyle="round")
            ax.plot(m, -i + dy, "o", ms=6, mfc=c if d["ok"] else "white", mec="white" if d["ok"] else c, mew=.8 if d["ok"] else 1.3, zorder=3)
    rows(ax, OLD)
    ax.axvline(0, color=INK2, lw=.9)
    ax.set_xlim(-.7, .7)
    ax.set_xlabel("Spearman $\\rho$, seed 0")
    L = plt.Line2D
    fig.legend([L([], [], marker="o", color=ORANGE, mec="white", ms=6), L([], [], marker="o", color=BLUE, mec="white", ms=6), L([], [], marker="o", ls="", mfc="white", mec=INK2, ms=5.5)],
               ["flows as distributed", "duplicates removed", "target spread below 0.01"], loc="upper center", ncol=2, bbox_to_anchor=(.38, -.07), handletextpad=.3, columnspacing=1, fontsize=7.5)
    save(fig, "f3_duplicates")


def fig_nine():
    T9 = OLD + NEW
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for i, T in enumerate(T9):
        r = pool["all"][T]
        ax.fill_between(np.maximum(r["null95"], 0), -i - .4, -i + .4, color="#e3e3e3", lw=0, zorder=1)
        ax.plot([r["mean"]] * 2, [-i - .4, -i + .4], color=INK2, lw=1.3, zorder=2)
        for j, h in enumerate(HOW):
            m, col = SHAPE[h]
            c = [r["cells"][f"{h}/{p}/10"] for p in POOL]
            v, y = [max(q["det"], 0) for q in c], -i + .33 - .132 * j
            ax.plot(v, [y, y], color=col, lw=1, zorder=3)
            for x, q in zip(v, c):
                ax.scatter(x, y, marker=m, s=27, facecolor=col if q["holm"] < .05 else "white", edgecolor=col, linewidth=1, zorder=4, clip_on=False)
    ax.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), lambda x: x ** 2))
    ax.set_xlim(0, 62)
    ax.set_xticks([0, 1, 5, 10, 20, 40, 60])
    rows(ax, T9)
    ax.axhline(-5.5, color=INK2, lw=.7, ls=(0, (4, 3)))
    ax.set_xlabel("target detection, % (square-root scale)")
    L = plt.Line2D
    fig.legend([L([], [], marker=m, ls="", mfc="white", mec=c, ms=6) for m, c in SHAPE.values()] + [L([], [], marker="o", ls="", mfc=INK2, mec=INK2, ms=6), L([], [], color="#e3e3e3", lw=8), L([], [], color=INK2, marker="|", ls="", ms=9, mew=1.4)],
               list(LONG.values()) + ["filled: differs from random", "ten random, 95% range", "mean of 200"], loc="upper center", ncol=3, bbox_to_anchor=(.52, .035))
    save(fig, "f4_nine")


def late(T):
    return [x["ceiling"] for x in curve if x["net"] == T and x["ceiling"] is not None]


def fig_gap():
    T9 = sorted(OLD + NEW, key=lambda t: -gap[f"{t}/whole"]["best_cross"])
    fig, ax = plt.subplots(figsize=(3.0, 3.1))
    for i, T in enumerate(T9):
        g = gap[f"{T}/whole"]
        ax.plot([max(g["loso"], 0), g["best_cross"]], [-i, -i], color=ORANGE, lw=2.4, zorder=1, solid_capstyle="butt")
        ax.plot([g["best_cross"], g["within"]], [-i, -i], color="#c9c9c9", lw=2.4, zorder=1, solid_capstyle="butt")
        ax.scatter(max(g["loso"], 0), -i, marker="D", s=34, color=ORANGE, edgecolor="white", linewidth=.8, zorder=3, clip_on=False)
        ax.scatter(g["best_cross"], -i, marker="o", s=40, color=BLUE, edgecolor="white", linewidth=.8, zorder=3)
        ax.scatter(g["within"], -i, marker="s", s=32, color=INK2, edgecolor="white", linewidth=.8, zorder=3, clip_on=False)
        if late(T):
            ax.scatter(np.mean(late(T)), -i, marker="s", s=30, facecolor="white", edgecolor=INK2, linewidth=1.2, zorder=4, clip_on=False)
    rows(ax, T9)
    ax.tick_params(axis="y", pad=8)  # markers at zero must not touch the names
    ax.set_xlim(0, 102)
    ax.set_xlabel("target detection, %")
    L = plt.Line2D
    fig.legend([L([], [], marker=m, ls="", mfc=c, mec=e, ms=6.5, mew=1) for m, c, e in (("D", ORANGE, "white"), ("o", BLUE, "white"), ("s", INK2, "white"), ("s", "white", INK2))],
               ["ten best by LOSO", "best source-trained (chosen in another seed)", "trained on the target, random split", "trained on the target, early to late"], loc="upper center", ncol=1, bbox_to_anchor=(.45, -.05), fontsize=7.5, labelspacing=.3)
    save(fig, "f5_gap")


SIG = ["cic17", "insdn", "usb", "cupid"]
FC = {"lgbm": ("#2a78d6", "o", "LightGBM"), "rf": ("#eb6834", "^", "random forest"), "et": ("#1baf7a", "v", "extra trees"), "lr": (INK2, "x", "logistic regression"), "mlp": ("#4a3aa7", "s", "MLP")}
single, dec_ = J(P / "single.json"), J(P / "decomp.json")


def fig_scatter4():
    fam_ = np.array([c["family"] for c in configs()])
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.9))
    for ax, T in zip(axs.flat, SIG):
        x, y = LS[f"L/{T}/whole"][0], LS[f"t/{T}"][0]
        ax.axhline(y.mean(), color=INK2, lw=.9, ls=(0, (4, 3)), zorder=1)
        for f, (c, m, _) in FC.items():
            i = fam_ == f
            ax.scatter(x[i], y[i], s=17, marker=m, color=c, linewidths=.9 if m == "x" else .3, edgecolors=None if m == "x" else "white", alpha=.85, zorder=3, clip_on=False)
        i = np.argsort(-x, kind="stable")[:10]
        ax.scatter(x[i], y[i], s=52, facecolors="none", edgecolors=INK, linewidths=.9, zorder=4, clip_on=False)
        ax.set_title(NAME[T], loc="left", color=INK)
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
    for ax in axs[1]:
        ax.set_xlabel("LOSO score, %")
    for ax in axs[:, 0]:
        ax.set_ylabel("target detection, %")
    L = plt.Line2D
    fig.legend([L([], [], marker=m, ls="", color=c, mec=c if m == "x" else "white", mew=1 if m == "x" else .3, ms=6) for c, m, _ in FC.values()] + [L([], [], marker="o", ls="", mfc="none", mec=INK, ms=7.5), L([], [], color=INK2, lw=.9, ls=(0, (4, 3)))],
               [n for *_, n in FC.values()] + ["ten best by LOSO", "mean of 200"], loc="upper center", ncol=4, bbox_to_anchor=(.5, .02), handletextpad=.4)
    fig.tight_layout()
    save(fig, "f6_scatter")


def fig_families():
    T9 = OLD + NEW
    fig, ax = plt.subplots(figsize=(3.0, 4.3))
    for i, T in enumerate(T9):
        x = single[T]
        v = [max(q, 0) for q in x["families"]]
        ax.plot([min(v), max(v)], [-i, -i], color=GRID, lw=4, solid_capstyle="round", zorder=1)
        ax.plot([x["mean"]] * 2, [-i - .36, -i + .36], color=INK2, lw=1.3, zorder=2)
        for (c, m, _), q, dy in zip(FC.values(), v, (.24, .12, 0, -.12, -.24)):
            ax.scatter(q, -i + dy, s=20, marker=m, color=c, linewidths=1 if m == "x" else .4, edgecolors=None if m == "x" else "white", zorder=3, clip_on=False)
        ax.scatter(max(x["rules"]["whole"]["ten"], 0), -i, s=40, marker="D", facecolors="none", edgecolors=INK, linewidths=1, zorder=4, clip_on=False)
    ax.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), lambda x: x ** 2))
    ax.set_xlim(0, 68)
    ax.set_xticks([0, 1, 5, 10, 20, 40, 60])
    rows(ax, T9)
    ax.tick_params(axis="y", pad=7)
    ax.axhline(-5.5, color=INK2, lw=.7, ls=(0, (4, 3)))
    ax.set_xlabel("target detection, % (square-root scale)")
    L = plt.Line2D
    fig.legend([L([], [], marker=m, ls="", color=c, mec=c if m == "x" else "white", mew=1 if m == "x" else .4, ms=5.5) for c, m, _ in FC.values()] + [L([], [], marker="D", ls="", mfc="none", mec=INK, ms=5.5), L([], [], color=INK2, marker="|", ls="", ms=9, mew=1.4)],
               [n for *_, n in FC.values()] + ["ten best by LOSO", "mean of 200"], loc="upper center", ncol=2, bbox_to_anchor=(.42, .03), handletextpad=.3, columnspacing=1, fontsize=7.5)
    save(fig, "f7_families")


def fig_single():
    fig, ax = plt.subplots(figsize=(2.8, 4.1))
    y, ticks = 0, []
    for T in SIG:
        ax.text(-.62, y, NAME[T], transform=ax.get_yaxis_transform(), va="center", color=INK, weight="bold", fontsize=8)
        y -= 1
        for k, q in single[T]["rules"].items():
            if k in ("wrank", "wz"):
                continue
            c = ORANGE if k == "whole" else BLUE
            ticks.append((y, "all sources (LOSO)" if k == "whole" else NAME[k[7:]] + " only"))
            if "adv" in q:
                ax.plot(q["adv"]["ci"], [y, y], color=c, lw=1.8, solid_capstyle="round")
                ax.scatter(q["adv"]["mean"], y, s=26, marker="D" if k == "whole" else "o", color=c, edgecolor="white", linewidth=.7, zorder=3)
            else:
                ax.text(1.5, y, "no ranking", va="center", color=INK2, fontsize=7.5)
            y -= 1
        y -= .35
    ax.axvline(0, color=INK2, lw=.9)
    ax.set_yticks([a for a, _ in ticks], [b for _, b in ticks])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(y + .9, .6)
    ax.set_xlabel("advantage over the mean of 200, points")
    save(fig, "f8_single")


def fig_features():
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    c = dec_["control"]
    ax.plot([0, 45], [0, 45], color=INK2, lw=.9, ls=(0, (4, 3)), zorder=1)
    ax.text(12.5, 13.3, "no advantage", rotation=45, rotation_mode="anchor", ha="center", va="bottom", color=INK2, fontsize=7.5)
    for name, g, col, m, z in (("14 random other features", None, "#84b9f3", "o", 2), ("14 inter-arrival features", ["time"], "#4a3aa7", "^", 3), ("14 length and byte features", ["length"], ORANGE, "s", 3), ("nothing removed", ["full"], INK, "D", 4)):
        q = [r for r in c if (r["set"] in g if g else r["set"].startswith("r"))]
        ax.scatter([r["mean"] for r in q], [r["ten"] for r in q], s=26, marker=m, color=col, edgecolor="white", linewidth=.6, zorder=z, label=name)
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 45)
    ax.set_aspect("equal")
    ax.set_xlabel("mean of 200, %")
    ax.set_ylabel("ten best by LOSO, %")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, bbox_to_anchor=(.52, .0), handletextpad=.2, columnspacing=1, fontsize=7.5)
    save(fig, "f9_features")


def fig_thresholds():
    """FPR on the target for thresholds set on the sources; grey: middle 80% of the 200 configurations with known sources."""
    th, z, T9 = J("c2/phase10/thresh.json"), np.load("c2/phase10/thresh_input.npz"), OLD + NEW
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    lo = 1e-3
    for m, (ax, a) in enumerate(zip(axes, (.001, .01))):
        ax.axvspan(lo * .6, 200 * a, color="#eef5ee", zorder=0, lw=0)
        ax.axvline(100 * a, color=INK2, lw=1.1, zorder=1)
        for i, T in enumerate(T9):
            f = np.concatenate([z[f"r/{T}/{s}"][:, 0, m, 0] for s in range(3)])
            q = np.maximum(100 * np.quantile(f, [.1, .9]), lo)
            ax.plot(q, [-i, -i], color="#dcdcdc", lw=5.5, solid_capstyle="butt", zorder=2)
            for rule, c, mk, d in (("seen", ORANGE, "o", .17), ("held", BLUE, "D", -.17)):
                v = np.maximum(100 * np.array(th[T]["alpha"][str(a)][rule]["ten_median_fpr"]), lo)
                ax.plot([v.min(), v.max()], [d - i, d - i], color=c, lw=1.1, zorder=3)
                ax.scatter(v, [d - i] * 3, s=22 if mk == "o" else 17, marker=mk, color=c, edgecolors="white", linewidths=.5, zorder=4)
        ax.axhline(-5.5, color=INK2, lw=.7, ls=(0, (4, 3)), zorder=1)
        rows(ax, T9)
        ax.set_xscale("log")
        ax.set_xlim(lo * .6, 100)
        ax.set_ylim(-8.6, .6)
        ax.set_xticks([1e-3, .01, .1, 1, 10, 100], ["≤0.001", "0.01", "0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_title(f"limit {100 * a:g}%", loc="left")
        ax.set_xlabel("FPR on the target, %")
    H = [plt.Line2D([], [], color=ORANGE, marker="o", ms=5, lw=1.1, mec="white", mew=.5), plt.Line2D([], [], color=BLUE, marker="D", ms=4.4, lw=1.1, mec="white", mew=.5), mp.Patch(color="#dcdcdc"), plt.Line2D([], [], color=INK2, lw=1.1), mp.Patch(color="#eef5ee")]
    fig.legend(H, ["threshold from known sources", "threshold from held-out sources", "all 200, middle 80% (known sources)", "limit", "up to twice the limit"], loc="upper center", bbox_to_anchor=(.53, .0), ncol=3, frameon=False, handletextpad=.6, columnspacing=1.6)
    fig.tight_layout(w_pad=1.6)
    save(fig, "f10_thresholds")


def tables():
    t = {}
    def sign(T, h, p, k, w="all"):
        c = pool[w][T]["cells"][f"{h}/{p}/{k}"]
        return 0 if c["holm"] >= .05 else 1 if c["det"] > pool[w][T]["mean"] else -1
    def read(T, k, w="all"):
        v = [sign(T, h, p, k, w) for h in HOW for p in POOL]
        x = [f"{n} {v.count(j)}/12" for n, j in (("better", 1), ("worse", -1)) if v.count(j)]
        return ", ".join(x) or "–"
    r = ["| Target | mean of 200 [95% range of ten random] | " + " | ".join(HOW.values()) + " | significant |", "|" + "---|" * 9]
    def cells(T, w="all"):
        x = pool[w][T]["cells"]
        return [" / ".join(f"**{f1(x[f'{h}/{p}/10']['det'])}**" if sign(T, h, p, 10, w) else f1(x[f"{h}/{p}/10"]["det"]) for p in POOL) for h in HOW]
    t["nolen"] = ["| Target | features | mean of 200 [95% range of ten random] | best of 200 | " + " | ".join(HOW.values()) + " | significant |", "|" + "---|" * 11]
    for T in ["cic17", "insdn", "usb", "hikari", *NEW]:
        for w, n in (("nolen_with", 39), ("nolen_without", 25)):
            x = pool[w][T]
            t["nolen"].append(f"| {NAME[T]} | {n} | {f1(x['mean'])} [{f1(x['null95'][0])}, {f1(x['null95'][1])}] | {f1(x['best'])} | " + " | ".join(cells(T, w)) + f" | {read(T, 10, w)} |")
    t["nolendiff"] = ["| Target | advantage, 39 features | 25 features | change [95% CI] | ρ, 39 features | 25 features | change [95% CI] |", "|" + "---|" * 7]
    for T, x in J(P / "nolen_diff.json").items():
        a, b = x["advantage"], x["rho"]
        pt = lambda v: f"{v:+.1f}".replace("-", "−")  # noqa: E731
        t["nolendiff"].append(f"| {NAME[T]} | {pt(a['with'])} | {pt(a['without'])} | {pt(a['diff'])} [{pt(a['ci'][0])}, {pt(a['ci'][1])}] | {sg(b['with'])} | {sg(b['without'])} | {sg(b['diff'])} [{sg(b['ci'][0])}, {sg(b['ci'][1])}] |")
    pt = lambda v: f"{v:+.1f}".replace("-", "−")  # noqa: E731
    con, q = J(P / "control.json")["sets"], ["| Removed | seed | mean of 200 | ten best by LOSO | advantage | more than half lost | no better than without lengths |", "|" + "---|" * 7]
    for k, n in (("full", "nothing"), ("length", "lengths and bytes")):
        q += [f"| {n} | {x['seed']} | {f1(x['mean'])} | {f1(x['ten'])} | {pt(x['ten'] - x['mean'])} | – | – |" for x in J(P / "decomp.json")["control"] if x["set"] == k]
    for x in con:
        n = "inter-arrival times" if x["set"] == "time" else f"random set {x['set']}"
        q.append(f"| {n} | {x['seed']} | {f1(x['mean'])} | {f1(x['mean'] + x['advantage'])} | {pt(x['advantage'])} | {'yes' if x['lost'] else 'no'} | {'yes' if x['as_bad'] else 'no'} |")
    t["control"] = q
    for T in OLD + NEW:
        x, c = pool["all"][T], cells(T)
        r.append(f"| {NAME[T]}{' (new)' if T in NEW else ''} | {f1(x['mean'])} [{f1(x['null95'][0])}, {f1(x['null95'][1])}] | " + " | ".join(c) + f" | {read(T, 10)} |")
    t["poolp"] = ["| Target | test | " + " | ".join(HOW.values()) + " |", "|" + "---|" * 8]
    for T in OLD + NEW:
        for n, q in (("ten random", "holm"), ("same family mix", "holm_mix")):
            t["poolp"].append(f"| {NAME[T]} | {n} | " + " | ".join(" / ".join(pv(pool["all"][T]["cells"][f"{h}/{p}/10"][q]) for p in POOL) for h in HOW) + " |")
    t["lists"] = ["| Target | 1 | 5 | 10 | 20 | 10, from 167 distinct settings |", "|" + "---|" * 6] + [f"| {NAME[T]} | " + " | ".join(read(T, k) for k in (1, 5, 10, 20)) + f" | {read(T, 10, 'distinct')} |" for T in OLD + NEW]
    t["nine"] = r
    pt = lambda v: f"{v + 0:+.1f}".replace("-", "−").replace("−0.0", "0.0").replace("+0.0", "0.0")  # noqa: E731
    dec = J(P / "decomp.json")["targets"]
    def ci(q):
        x = f"{pt(q['mean'])} [{pt(q['ci'][0])}, {pt(q['ci'][1])}]"
        return f"**{x}**" if q["ci"][0] > 0 or q["ci"][1] < 0 else x
    def rule(q, k="adv"):
        return "no ranking" if "no_ranking" in q else ci(q[k])
    refit = J("c2/phase10/thresh.json")
    r = ["| Target | mean of 200 | LOSO: ten best | LOSO: first choice | LOSO, raw: advantage | LOSO, ranks: advantage | LOSO, z-scores: advantage | worst source: advantage | pooled validation: advantage |", "|" + "---|" * 9]
    for T, x in J(P / "primary.json").items():
        q, d = x["rules"]["loso"], dec[T]
        r.append(f"| {NAME[T]}{' (new)' if T in NEW else ''} | {f1(x['mean'])} | {f1(q['ten'])} | {f1(q['first'])} | {rule(d['loso'])} | {rule(single[T]['rules']['wrank'])} | {rule(single[T]['rules']['wz'])} | {rule(d['worst'])} | {rule(d['pooled']) if 'pooled' in d else pt(refit[T]['pooled_change']['raw']['advantage'])} |")
    t["split"] = ["| Target | rule | advantage | family part | member part |", "|" + "---|" * 5]
    for T in ("cic17", "insdn", "usb", "cupid"):
        for k, n in (("loso", "LOSO"), ("worst", "worst source"), ("pooled", "pooled validation")):
            if k in dec[T]:
                t["split"].append(f"| {NAME[T]} | {n} | " + " | ".join(rule(dec[T][k], w) for w in ("adv", "family", "member")) + " |" if "adv" in dec[T][k] else f"| {NAME[T]} | {n} | no ranking | – | – |")
    t["primary"] = r
    r = ["| Target | ranked by | ten best | advantage | family part | shared |", "|" + "---|" * 6]
    for T in SIG + [k for k in OLD + NEW if k not in SIG]:
        for k, q in single[T]["rules"].items():
            if k not in ("wrank", "wz"):
                n = "all sources (LOSO)" if k == "whole" else NAME[k[7:]]
                r.append(f"| {NAME[T]} | {n} | " + (f"{f1(q['ten'])} | {rule(q)} | {rule(q, 'family')} | {'–' if k == 'whole' else format(q['shared'], '.1f')} |" if "adv" in q else "no ranking | – | – | – |"))
    t["single"] = r
    r = ["| Target | mean of 200 | mean of families | " + " | ".join(FN.values()) + " |", "|" + "---|" * 8]
    t["fammeans"] = r + [f"| {NAME[T]} | {f1(single[T]['mean'])} | {f1(np.mean(single[T]['families']))} | " + " | ".join(f1(v) for v in single[T]["families"]) + " |" for T in OLD + NEW]
    r = ["| Target | " + " | ".join({**HOW, "equal_families": "blocks: families weighted equally"}[c] for c in CH) + " |", "|" + "---|" * (len(CH) + 1)]
    pk = {"whole": "whole network", "rank": "rank mean", "z": "z mean", "wrank": "rank mean, whole", "wz": "z mean, whole", "equal_families": "equal families"}
    n = 0
    for T in OLD:
        c = [sg(rho3(T, "blocks"))]
        for k in CH[1:]:
            ch = paired[T][pk[k]]["changed"]
            n += ch
            c.append(f"**{sg(rho3(T, k))}**" if ch else sg(rho3(T, k)))
        r.append(f"| {NAME[T]} | " + " | ".join(c) + " |")
    print("changed cells", n)
    t["choices"] = r
    r = ["| Target | ten best by LOSO | best source-trained, chosen in another seed | trained on the target, random split | trained on the target, early to late | selection gap | transfer gap |", "|---|---|---|---|---|---|---|"]
    for T in sorted(OLD + NEW, key=lambda t: -gap[f"{t}/whole"]["best_cross"]):
        g, l = gap[f"{T}/whole"], late(T)
        ls = "no timestamps" if not l else f"{min(l):.1f}–{max(l):.1f}" if f"{min(l):.1f}" != f"{max(l):.1f}" else f"{l[0]:.1f}"
        r.append(f"| {NAME[T]} | {f1(g['loso'])} | {g['best_cross']:.1f} | {g['within']:.1f} | {ls} | {g['select_gap']:.1f} | {g['transfer_gap']:.1f} |")
    t["gap"] = r
    r = ["| Target | scoring | ρ, seeds 0 / 1 / 2 | ρ within families | family LOSO ranks first | best family on the target |", "|---|---|---|---|---|---|"]
    F = list(FN)
    for T in OLD + NEW:
        for h in ("whole", "blocks"):
            q = [fam[f"{T}/{h}/{s}"] for s in range(3)]
            b = [[max(F, key=lambda f: x["families"][f][j]) for x in q] for j in (0, 1)]
            nm = lambda v: FN[v[0]] if len(set(v)) == 1 else " / ".join(FN[x] for x in v)  # noqa: E731
            r.append(f"| {NAME[T]} | {'whole network' if h == 'whole' else 'time blocks'} | " + " / ".join(sg(x["rho"]) for x in q) + " | " + " / ".join(sg(x["within"]) for x in q) + f" | {nm(b[0])} | {nm(b[1])} |")
    t["family"] = r
    M = ("100", "300", "1000", "3000", "10000")
    r = ["| Target | split | " + " | ".join(f"{int(m):,} labels" for m in M) + " | all early flows |", "|" + "---|" * 8]
    for T in OLD + NEW:
        x = [q for q in curve if q["net"] == T]
        if x:
            c = [sum((q["curve"].get(m, []) for q in x), []) for m in M]
            r.append(f"| {NAME[T]} | {x[0]['split']} | " + " | ".join(f"{np.median(v):.1f} [{f1(min(v))}, {f1(max(v))}]" if v else "–" for v in c) + f" | {np.mean(late(T)):.1f} |")
    t["curve"] = r
    r = ["| Target | ρ with | ρ without | change [95% CI] | ten best by LOSO, with → without | mean of 200, with → without |", "|---|---|---|---|---|---|"]
    for T, x in J(P / "noport.json").items():
        a, b, d = x["with"], x["without"], x["delta"]
        r.append(f"| {NAME[T]} | {sg(a[0][0])} | {sg(b[0][0])} | {sg(d[0])} [{sg(d[1])}, {sg(d[2])}] | {f1(a[1])} → {f1(b[1])} | {f1(a[2])} → {f1(b[2])} |")
    t["noport"] = r
    n8, cur = Path("c2/phase8/n8.md").read_text(encoding="utf-8"), []
    r = ["| Target | 0.1% | 0.5% | 1% | 5% | 10% | ROC-AUC |", "|" + "---|" * 7]
    sec = n8[n8.index("## N8a"):n8.index("Targets with a positive")]
    for T in OLD:
        l = [c for c in re.search(rf"^\| {T} \|(.*)\|$", sec, re.M)[1].split(" | ")]
        for c in l:
            v = np.mean([float(x) for x in re.findall(r"([+-]\d\.\d\d) \[", c)])
            cur.append(f"{sg(v)}<br>{'too few flows' if 'not valid' in c else re.search(r'[*][*](.*?)[*][*]', c)[1]}")
        r.append(f"| {NAME[T]} | " + " | ".join(cur) + " |")
        cur = []
    t["fpr"] = r
    conf = Path("c2/phase9/confirm.md").read_text(encoding="utf-8")
    r = ["| Target | scoring | ten best by LOSO | mean of 200 | best of 200 | ρ, seeds 0 / 1 / 2 | Holm *p*, seeds 0 / 1 / 2 | signal |", "|---|---|---|---|---|---|---|---|"]
    for T in NEW:
        for h in ("whole", "blocks"):
            c = [x.strip() for x in re.search(rf"^\| {T} \| {h} \| 10 \|(.*)\|$", conf, re.M)[1].split("|")]
            rh = " / ".join(re.match(r"[+-]\d\.\d\d", x)[0].replace("-", "−") for x in c[4:7])
            r.append(f"| {NAME[T]} | {'whole network' if h == 'whole' else 'time blocks'} | {c[0]} | {c[1]} | {c[3]} | {rh} | {c[7] if T == 'cupid' else 'not tested'} | {'yes' if T == 'cupid' else 'no'} |")
    t["confirm"] = r
    th = J("c2/phase10/thresh.json")
    pc = lambda v: "0.0" if 100 * v < .05 else f"{100 * v:.1f}"  # noqa: E731
    r = ["| Target | limit 0.1%: known sources | limit 0.1%: held-out sources | limit 0.1%: threshold on the target | limit 1%: known sources | limit 1%: held-out sources | limit 1%: threshold on the target |", "|" + "---|" * 7]
    for T in OLD + NEW:
        c = []
        for a in ("0.001", "0.01"):
            for k in ("seen", "held"):
                x = th[T]["alpha"][a][k]
                v = f"{pc(x['ten_mean'][0])} / {pc(x['ten_mean'][1])}"
                c.append({"exceeded": f"**{v}**", "not stable": f"*{v}*", "holds": v}[x["verdict"]])
            c.append(pc(th[T]["alpha"][a]["target"]["ten_mean"][1]))
        r.append(f"| {NAME[T]}{' (new)' if T in NEW else ''} | " + " | ".join(c) + " |")
    t["thresh"] = r
    r = ["| Target | limit | FPR at most the limit | above twice | above ten times | usable: all 200 | LOSO | LOSO minus all, points | worst source | pooled validation |", "|" + "---|" * 10]
    pp = lambda v: f"{100 * v + 0:+.1f}".replace("-", "−").replace("−0.0", "0.0").replace("+0.0", "0.0")  # noqa: E731
    def star(q):
        return "no ranking" if "no_ranking" in q else f"**{pc(q['ten'])}**" if q["ci"][0] > 0 or q["ci"][1] < 0 else pc(q["ten"])
    for T in OLD + NEW:
        for a, n in (("0.001", "0.1%"), ("0.01", "1%")):
            x = th[T]["alpha"][a]
            u, l = x["usable"], x["all"]
            d = f"{pp(u['loso']['difference'])} [{pp(u['loso']['ci'][0])}, {pp(u['loso']['ci'][1])}]" if l["usable"] else "–"
            r.append(f"| {NAME[T]} | {n} | {pc(l['within'])} | {pc(l['above2'])} | {pc(l['above10'])} | {pc(l['usable'])} | {star(u['loso'])} | {d} | {star(u['worst'])} | {star(u['pooled'])} |")
    t["usable"] = r
    un = J("c2/phase10/thresh_unlab.json")
    r = ["| Target | " + " | ".join(f"limit {n}: {c}" for n in ("0.1%", "1%") for c in ("no attacks", "1% attacks", "5% attacks", "threshold on the target")) + " |", "|" + "---|" * 9]
    for T in OLD + NEW:
        c = []
        for m, a in enumerate(("0.001", "0.01")):
            for p in ("0.0", "0.01", "0.05"):
                x = un[T]["cells"][f"{'random' if T == 'hikari' else 'time'}/{p}/{a}"]
                assert x["verdict"] != "exceeded"
                v = f"{pc(x['mean'][0])} / {pc(x['mean'][1])}"
                c.append(v if x["verdict"] == "holds" else f"*{v}*")
            c.append(pc((un[T]["target_tpr_late"] or un[T]["target_tpr"])[m]))
        r.append(f"| {NAME[T]}{' (new)' if T in NEW else ''} | " + " | ".join(c) + " |")
    t["unlab"] = r
    ov = J("c2/phase10/overlap.json")
    r = ["| Network | test in training flows of the sources | `dev_eval` in training flows of the other networks | `dev_eval` in own `dev_fit` | test in own `dev_fit` | same start time |", "|" + "---|" * 6]
    def two(x, k):
        q = [[np.max([z[c][0] for z in (x[u][k] if isinstance(x[u][k], list) else [x[u][k]])]) for c in ("benign", "attack")] for u in ("as_distributed", "unique")]
        return " → ".join(" / ".join(f"{v:.1f}" for v in w) for w in q)
    for T in OLD + ["bot", "cic18"] + NEW:
        x = ov[T]
        st = f"{np.mean([100 * z['same_time'] / z['shared'] for z in x['same_time']]):.0f}" if x.get("same_time") and x["same_time"][0]["shared"] >= 100 else "–"
        r.append(f"| {NAME[T]} | " + " | ".join(two(x, k) if k in x["unique"] else "–" for k in ("test_sources", "eval_others", "eval_own", "test_own")) + f" | {st} |")
    t["overlap"] = r
    rea = Path("c2/phase8/reanalysis.md").read_text(encoding="utf-8")
    r = ["| Target | scoring | ten best by LOSO | mean of 200 | best of 200 | Holm *p* against ten random | Holm *p*, same family mix |", "|---|---|---|---|---|---|---|"]
    for T in OLD:
        for h in ("whole", "blocks"):
            c = [x.strip() for x in re.search(rf"^\| {T} \| {h} \| 10 \|(.*)\|$", rea, re.M)[1].split("|")]
            r.append(f"| {NAME[T]} | {'whole network' if h == 'whole' else 'time blocks'} | {c[0].replace('-0.0', '0.0')} | {c[1]} | {c[3]} | {c[4]} | {c[5]} |")
    t["seeds"] = r
    return t


if __name__ == "__main__":
    for f in (fig_protocol, fig_choices, fig_dedup, fig_nine, fig_gap, fig_scatter4, fig_families, fig_single, fig_features, fig_thresholds):
        f()
    T = tables()
    if MS.exists():
        s = MS.read_text(encoding="utf-8")
        for k in re.findall(r"<!-- table:(\w+) -->", s):
            s = re.sub(rf"(<!-- table:{k} -->\n).*?(<!-- /table -->)", lambda m: m[1] + "\n" + "\n".join(T[k]) + "\n\n" + m[2], s, flags=re.S)  # noqa: B023
        MS.write_text(s, encoding="utf-8", newline="\n")
        print("unused tables:", set(T) - set(re.findall(r"<!-- table:(\w+) -->", s)))
    else:
        for k, v in T.items():
            print(f"\n== {k}\n" + "\n".join(v))
