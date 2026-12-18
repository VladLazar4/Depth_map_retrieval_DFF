"""
Part 4 - Analysis of the results (Khadija Gaizi)
================================================

Reads the metrics written by `bash run.sh test_voting --data rook|bcom` (results/<dataset>/metrics.csv)
and produces the comparison with the paper used in the report. It needs no dataset, no GPU and
runs in a few seconds:

    bash run.sh analysis

Outputs (results/analysis/)
---------------------------
reproduction_vs_paper.png   our Tables 2 and 3 (b<>com, Eq. 7) against the paper, cell by cell
l1_vs_patch_size.png        error vs patch size, every operator, rook and b<>com (object pixels)
gains_13x13.png             how much Auto-Switch and Voting reduce the error, per operator
per_scene_13x13.png         error of every operator on every b<>com scene and the rook
metric_effect.png           the same results with the two normalisations of Eq. 7
runtime_13x13.png           runtime vs error on the rook
summary.md                  all key numbers of the report (agreement with the paper, gains, best configs)

Two normalisations of Eq. 7
---------------------------
* "Eq. 7 (all pixels)":   sum of |D - D_gt| over the counted object pixels, divided by Nx * Ny (the formula
                          exactly as printed in the paper). Background pixels count as zero error.
* "object pixels only":   the same sum divided by the number of counted object pixels (the mean error of
                          an object pixel). This is the physically meaningful number.
The paper's values match the first one (see summary.md), so the tables compare with it, and the report
gives both.
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "analysis"

OPERATORS = ["GLVA", "GLVN", "CONT", "GRAT", "LAPD", "DCTE"]
PATCHES = [5, 9, 13, 17, 21]
SCENES = ["cars", "dices", "piano", "table", "woods"]

# Fixed colour per operator (validated categorical palette, slots 1-6) + a marker as second encoding
COLORS = dict(zip(OPERATORS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
MARKERS = dict(zip(OPERATORS, ["o", "s", "^", "D", "v", "P"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Paper, Tables 2 and 3: (argmax, auto-switch) for patch sizes 5, 9, 13, 17, 21
PAPER = {
    "no": {
        "GRAT": [(33.7, 27.24), (17.71, 8.34), (12.43, 5.27), (10.73, 4.29), (9.86, 4.01)],
        "LAPD": [(31.73, 23.33), (16.44, 7.57), (11.93, 4.91), (10.63, 4.11), (9.96, 3.89)],
        "DCTE": [(29.53, 29.38), (14.83, 14.11), (9.5, 9.08), (8.23, 8.04), (7.92, 7.8)],
        "CONT": [(15.78, 5.89), (11.79, 2.79), (11.0, 2.25), (10.78, 2.21), (10.85, 2.29)],
        "GLVA": [(15.89, 6.88), (10.69, 3.25), (9.23, 2.98), (8.34, 3.22), (7.71, 3.54)],
        "GLVN": [(15.52, 13.41), (9.03, 5.16), (7.99, 3.94), (7.55, 3.95), (7.34, 4.22)],
    },
    "yes": {
        "GRAT": [(32.04, 23.24), (13.53, 4.88), (9.35, 3.13), (7.81, 2.83), (7.22, 2.85)],
        "LAPD": [(29.82, 19.01), (12.74, 4.57), (9.11, 3.0), (7.66, 2.77), (7.13, 2.8)],
        "DCTE": [(28.16, 28.08), (13.35, 13.08), (8.95, 8.84), (7.99, 7.96), (7.91, 7.92)],
        "CONT": [(14.24, 3.77), (10.24, 1.61), (9.39, 1.54), (8.76, 1.63), (8.38, 1.88)],
        "GLVA": [(14.31, 4.15), (10.03, 1.72), (8.78, 1.91), (7.92, 2.38), (7.06, 2.89)],
        "GLVN": [(12.82, 10.94), (8.22, 3.6), (7.51, 2.99), (7.32, 3.29), (7.23, 3.68)],
    },
}


def paper(op, s, sel, voting):
    return PAPER[voting][op][PATCHES.index(s)][0 if sel == "argmax" else 1]


# ------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------

def load(path):
    """metrics.csv -> {(op, s, selection, voting): row} with floats."""
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["operator"], int(r["patch_size"]), r["selection"], r["voting"])
            rows[key] = {k: (float(v) if k in ("l1_planes", "l1_mm", "l1_planes_eq7", "runtime_s") else v)
                         for k, v in r.items()}
    return rows


def style(ax):
    from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
    if ax.get_yscale() == "log":
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    if ax.get_xscale() == "log":
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[ANALYSIS] wrote results/analysis/{name}")


# ------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------

def fig_reproduction(bcom):
    """Cell-by-cell comparison of our b<>com Tables 2/3 (Eq. 7) with the paper's."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    stats = {}
    for ax, voting, title in zip(axes, ["no", "yes"], ["Table 2 (no voting)", "Table 3 (with voting)"]):
        xs, ys = [], []
        for op in OPERATORS:
            for sel, filled in [("argmax", False), ("auto_switch", True)]:
                px = [paper(op, s, sel, voting) for s in PATCHES]
                py = [bcom[(op, s, sel, voting)]["l1_planes_eq7"] for s in PATCHES]
                xs += px
                ys += py
                ax.scatter(px, py, s=46, marker=MARKERS[op], linewidths=1.4,
                           facecolors=COLORS[op] if filled else "white", edgecolors=COLORS[op], zorder=3)
        xs, ys = np.array(xs), np.array(ys)
        lim = [0.2, 45]
        ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=1)
        ax.text(30, 36, "ours = paper", color=INK2, fontsize=8, rotation=37)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_xlabel("Paper, L1 error [planes]", color=INK)
        style(ax)
        r = np.corrcoef(np.log(xs), np.log(ys))[0, 1]
        stats[voting] = r
        ax.text(0.03, 0.95, f"log-correlation r = {r:.2f}", transform=ax.transAxes, color=INK, fontsize=9, va="top")
    axes[0].set_ylabel("Ours on b<>com (5 scenes), Eq. 7 [planes]", color=INK)

    handles = [plt.Line2D([], [], ls="", marker=MARKERS[op], color=COLORS[op], markersize=7, label=op) for op in OPERATORS]
    handles += [plt.Line2D([], [], ls="", marker="o", markerfacecolor=INK2, markeredgecolor=INK2, label="Auto-Switch (filled)"),
                plt.Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=INK2, label="Argmax (hollow)")]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Reproduction of the paper's Tables 2 and 3 - one point per table cell", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "reproduction_vs_paper.png")
    return stats


def fig_patch_size(rook, bcom):
    """Final method (Auto-Switch + voting) and argmax, error on object pixels vs patch size."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, data, title in zip(axes, [bcom, rook], ["b<>com (paper's scenes, mean of 5)", "Rook (teacher's hologram)"]):
        for op in OPERATORS:
            ys = [data[(op, s, "auto_switch", "yes")]["l1_planes"] for s in PATCHES]
            ax.plot(PATCHES, ys, color=COLORS[op], marker=MARKERS[op], lw=2, markersize=7, label=op)
            ya = [data[(op, s, "argmax", "yes")]["l1_planes"] for s in PATCHES]
            ax.plot(PATCHES, ya, color=COLORS[op], lw=1, ls=":", alpha=0.8)
        ax.set_yscale("log")
        ax.set_xticks(PATCHES)
        ax.set_xticklabels([f"{s}x{s}" for s in PATCHES])
        ax.set_xlabel("Patch size", color=INK)
        ax.set_title(title, color=INK, fontsize=11)
        style(ax)
    axes[0].set_ylabel("Mean error of an object pixel [planes]", color=INK)
    axes[1].legend(frameon=False, fontsize=9, title="solid: Auto-Switch + voting\ndotted: Argmax + voting",
                   title_fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Error vs patch size (object pixels only)", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "l1_vs_patch_size.png")


def gains(data, s=13):
    """Relative error reduction of Auto-Switch (vs argmax, no voting) and of voting (on top of Auto-Switch)."""
    out = {}
    for op in OPERATORS:
        arg = data[(op, s, "argmax", "no")]["l1_planes"]
        sw = data[(op, s, "auto_switch", "no")]["l1_planes"]
        vote = data[(op, s, "auto_switch", "yes")]["l1_planes"]
        out[op] = (100 * (arg - sw) / arg, 100 * (sw - vote) / sw)
    return out


def fig_gains(rook, bcom):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    x = np.arange(len(OPERATORS))
    w = 0.38
    for ax, data, title in zip(axes, [bcom, rook], ["b<>com (mean of 5 scenes)", "Rook"]):
        g = gains(data)
        a = [g[op][0] for op in OPERATORS]
        v = [g[op][1] for op in OPERATORS]
        b1 = ax.bar(x - w / 2 - 0.01, a, w, color="#257de0", label="Auto-Switch vs Argmax")
        b2 = ax.bar(x + w / 2 + 0.01, v, w, color="#f47230", label="Voting on top of Auto-Switch")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + (2 if h >= 0 else -6), f"{h:.0f}%",
                        ha="center", fontsize=8, color=INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_ylim(-35, 105)
        ax.set_xticks(x)
        ax.set_xticklabels(OPERATORS)
        ax.set_title(title, color=INK, fontsize=11)
        style(ax)
    axes[0].set_ylabel("Error reduction at 13x13 [%]\n(object pixels; negative = worse)", color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.suptitle("What each contribution of the paper brings", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "gains_13x13.png")


def fig_per_scene(scenes, rook, s=13):
    names = SCENES + ["rook"]
    M = np.array([[(scenes[n] if n != "rook" else rook)[(op, s, "auto_switch", "yes")]["l1_planes"] for op in OPERATORS]
                  for n in names])
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(np.log10(M), cmap="Blues", aspect="auto", vmin=np.log10(M.min()) - 0.3, vmax=np.log10(M.max()))
    for i in range(len(names)):
        for j in range(len(OPERATORS)):
            dark = np.log10(M[i, j]) > np.log10(M.min()) + 0.6 * (np.log10(M.max()) - np.log10(M.min()))
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9, color="white" if dark else INK)
    ax.set_xticks(range(len(OPERATORS)))
    ax.set_xticklabels(OPERATORS)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.tick_params(colors=INK, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("log10 error [planes]", color=INK2)
    ax.set_title(f"Error of an object pixel [planes], {s}x{s}, Auto-Switch + voting", color=INK, fontsize=11)
    save(fig, "per_scene_13x13.png")
    return M


def fig_metric_effect(rook, bcom, s=13):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    x = np.arange(len(OPERATORS))
    w = 0.26
    for ax, data, title in zip(axes, [bcom, rook], ["b<>com (mean of 5 scenes)", "Rook"]):
        obj = [data[(op, s, "auto_switch", "yes")]["l1_planes"] for op in OPERATORS]
        eq7 = [data[(op, s, "auto_switch", "yes")]["l1_planes_eq7"] for op in OPERATORS]
        pap = [paper(op, s, "auto_switch", "yes") for op in OPERATORS]
        ax.bar(x - w - 0.02, pap, w, color="#666666", label="Paper")
        ax.bar(x, eq7, w, color="#257de0", label="Ours, Eq. 7 (all pixels)")
        ax.bar(x + w + 0.02, obj, w, color="#f47230", label="Ours, object pixels only")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(OPERATORS)
        ax.set_title(title, color=INK, fontsize=11)
        style(ax)
    axes[0].set_ylabel(f"L1 error [planes], {s}x{s}, Auto-Switch + voting", color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Same results, two normalisations of Eq. 7", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "metric_effect.png")


def fig_runtime(rook, s=13):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for op in OPERATORS:
        r = rook[(op, s, "auto_switch", "yes")]
        ax.scatter(r["runtime_s"], r["l1_planes"], s=70, color=COLORS[op], marker=MARKERS[op], zorder=3)
        ax.annotate(op, (r["runtime_s"], r["l1_planes"]), xytext=(6, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Runtime of Parts 2 + 3 for one configuration [s] (RTX 3050 laptop)", color=INK)
    ax.set_ylabel("Error of an object pixel [planes]", color=INK)
    ax.set_title(f"Rook, {s}x{s}, Auto-Switch + voting: cost vs accuracy", color=INK, fontsize=11)
    style(ax)
    save(fig, "runtime_13x13.png")


# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------

def best(data, key="l1_planes"):
    k = min(data, key=lambda k: data[k][key])
    return k, data[k]


def write_summary(rook, bcom, scenes, corr, M):
    L = ["# Part 4 - key numbers for the report", ""]
    L += ["All errors in planes (1 plane = (z_max - z_min) / 250).", ""]

    L += ["## 1. Agreement with the paper (b<>com, Eq. 7 as printed: divided by all pixels)", ""]
    for voting, name in [("no", "Table 2"), ("yes", "Table 3")]:
        diffs = []
        for op in OPERATORS:
            for s in PATCHES:
                for sel in ("argmax", "auto_switch"):
                    diffs.append(bcom[(op, s, sel, voting)]["l1_planes_eq7"] - paper(op, s, sel, voting))
        diffs = np.array(diffs)
        L.append(f"- {name}: log-correlation with the paper r = {corr[voting]:.2f}, "
                 f"median |ours - paper| = {np.median(np.abs(diffs)):.2f} planes over 60 cells")
    L.append("")
    L.append("| Operator, 13x13, voting | Paper argmax/auto | Ours argmax/auto (Eq. 7) |")
    L.append("|---|---|---|")
    for op in OPERATORS:
        a, b = paper(op, 13, "argmax", "yes"), paper(op, 13, "auto_switch", "yes")
        c, d = bcom[(op, 13, "argmax", "yes")]["l1_planes_eq7"], bcom[(op, 13, "auto_switch", "yes")]["l1_planes_eq7"]
        L.append(f"| {op} | {a:.2f} / {b:.2f} | {c:.2f} / {d:.2f} |")
    L.append("")

    L += ["## 2. Same results per object pixel", ""]
    for name, data in [("b<>com", bcom), ("rook", rook)]:
        (op, s, sel, v), r = best(data)
        L.append(f"- Best on {name}: {op} {s}x{s} {sel} voting={v}: {r['l1_planes']:.2f} planes "
                 f"({r['l1_mm']:.3f} mm), Eq. 7 value {r['l1_planes_eq7']:.2f}")
        ratio = np.median([data[k]["l1_planes"] / data[k]["l1_planes_eq7"] for k in data if data[k]["l1_planes_eq7"] > 0])
        L.append(f"  - per-object-pixel error / Eq. 7 error = {ratio:.1f} "
                 f"(so the counted object pixels are about {100 / ratio:.0f}% of the image)")
    L.append("")

    L += ["## 3. Gains at 13x13 (object pixels)", "", "| Operator | b<>com: Auto-Switch | b<>com: Voting | Rook: Auto-Switch | Rook: Voting |", "|---|---|---|---|---|"]
    gb, gr = gains(bcom), gains(rook)
    for op in OPERATORS:
        L.append(f"| {op} | {gb[op][0]:.0f}% | {gb[op][1]:.0f}% | {gr[op][0]:.0f}% | {gr[op][1]:.0f}% |")
    L.append("")

    L += ["## 4. Per scene, 13x13, Auto-Switch + voting (object pixels)", "",
          "| Scene | " + " | ".join(OPERATORS) + " |", "|---" * (len(OPERATORS) + 1) + "|"]
    for name, row in zip(SCENES + ["rook"], M):
        L.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in row) + " |")
    L.append("")

    L += ["## 5. Best patch size per operator (Auto-Switch + voting, object pixels)", "",
          "| Operator | b<>com | Rook |", "|---|---|---|"]
    for op in OPERATORS:
        sb = min(PATCHES, key=lambda s: bcom[(op, s, "auto_switch", "yes")]["l1_planes"])
        sr = min(PATCHES, key=lambda s: rook[(op, s, "auto_switch", "yes")]["l1_planes"])
        L.append(f"| {op} | {sb}x{sb} ({bcom[(op, sb, 'auto_switch', 'yes')]['l1_planes']:.2f}) | "
                 f"{sr}x{sr} ({rook[(op, sr, 'auto_switch', 'yes')]['l1_planes']:.2f}) |")
    L.append("")
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("[ANALYSIS] wrote results/analysis/summary.md")
    return "\n".join(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rook = load(RESULTS / "rook" / "metrics.csv")
    bcom = load(RESULTS / "bcom" / "metrics.csv")
    scenes = {s: load(RESULTS / "bcom" / s / "metrics.csv") for s in SCENES}

    corr = fig_reproduction(bcom)
    fig_patch_size(rook, bcom)
    fig_gains(rook, bcom)
    M = fig_per_scene(scenes, rook)
    fig_metric_effect(rook, bcom)
    fig_runtime(rook)
    print(write_summary(rook, bcom, scenes, corr, M))


if __name__ == "__main__":
    main()
