"""
Tables and figures of the extensions (Section 5 of the report), from results/extensions/rows_*.csv
written by code/extensions.py. Runs in a few seconds:  python3 code/extensions_report.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extensions"
SCENES = ["cars", "dices", "piano", "table", "woods"]
OPS = ["GLVN", "DCTE", "LAPD", "CONT"]
COLORS = {"GLVN": "#f47230", "DCTE": "#008a17", "LAPD": "#ee7fac", "CONT": "#00b894"}  # same colours as analysis.py
MARKERS = {"GLVN": "s", "DCTE": "P", "LAPD": "v", "CONT": "^"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def load():
    """value[(experiment, variant)][scene] = number"""
    val = defaultdict(dict)
    for f in sorted(OUT.glob("rows_*.csv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                val[(r["experiment"], r["variant"])][r["scene"]] = float(r["value"])
    return val


def mean(val, exp, variant, scenes):
    v = [val[(exp, variant)][s] for s in scenes if s in val.get((exp, variant), {})]
    return float(np.mean(v)) if len(v) == len(scenes) else None


def main():
    val = load()
    scenes = [s for s in SCENES if any(s in d for d in val.values())]
    # only scenes with both parts finished count in the averages
    done_main = [s for s in scenes if s in val.get(("paper", "GLVN"), {})]
    print(f"[EXT-REPORT] scenes: {done_main}")
    S = done_main

    # ---- the combined CSV
    with open(OUT / "extensions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "variant"] + SCENES + ["mean"])
        for (exp, var), d in val.items():
            m = mean(val, exp, var, S)
            w.writerow([exp, var] + [f"{d[s]:.4f}" if s in d else "" for s in SCENES] + [f"{m:.4f}" if m is not None else ""])

    L = ["# Extensions - mean over the b<>com scenes", "",
         f"Scenes: {', '.join(S)}. Error of an object pixel in planes, 13 x 13 patch; 'paper' = Auto-Switch + voting.", ""]

    def row_pct(new, base):
        return f"{new:.2f} ({100 * (new - base) / base:+.0f}%)"

    # ---- E1 + E3: improvements of the final depth
    L += ["## E1 confidence-weighted voting and E3 sub-plane depth", "",
          "| Operator | Paper method | E1 z-score | E1 z-score^2 | E1 relative peak | E3 sub-plane |", "|---|---|---|---|---|---|"]
    e1 = {}
    for op in OPS:
        base = mean(val, "paper", op, S)
        if base is None:
            continue
        cells = [f"{base:.2f}"]
        for wname in ("z-score", "z-score^2", "relative peak"):
            m = mean(val, "E1 confidence voting", f"{op} | {wname}", S)
            cells.append(row_pct(m, base) if m is not None else "-")
            e1[(op, wname)] = m
        m3 = mean(val, "E3 sub-plane", op, S)
        cells.append(row_pct(m3, base) if m3 is not None else "-")
        L.append(f"| {op} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- E2: coverage
    L += ["## E2 confidence map: error of the most confident pixels", "",
          "| Operator | 10% | 25% | 50% | 75% | 90% | 100% | corr(confidence, error) |", "|---|---|---|---|---|---|---|---|"]
    for op in OPS:
        cells = []
        for k in (10, 25, 50, 75, 90, 100):
            m = mean(val, "E2 confidence map", f"{op} | most confident {k}%", S)
            cells.append(f"{m:.2f}" if m is not None else "-")
        rho = mean(val, "E2 confidence map", f"{op} | corr(confidence, error)", S)
        cells.append(f"{rho:.2f}" if rho is not None else "-")
        L.append(f"| {op} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- E6: planes
    L += ["## E6 fewer planes and coarse-to-fine", "",
          "| Operator | N = 250 (paper) | N = 125 | N = 50 | N = 25 | coarse-to-fine (25 + 21) | FM time, 250 planes [s] |",
          "|---|---|---|---|---|---|---|"]
    for op in OPS:
        base = mean(val, "paper", op, S)
        if base is None:
            continue
        cells = [f"{base:.2f}"]
        for n in (125, 50, 25):
            m = mean(val, "E6 fewer planes", f"{op} | N = {n}", S)
            cells.append(f"{m:.2f}" if m is not None else "-")
        m = mean(val, "E6 coarse-to-fine", f"{op} | 25 + 21 planes", S)
        cells.append(f"{m:.2f}" if m is not None else "-")
        t = mean(val, "runtime", op, S)
        cells.append(f"{t:.0f}" if t is not None else "-")
        L.append(f"| {op} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- E5: fusion
    L += ["## E5 operator fusion", "", "| Operators | Error |", "|---|---|"]
    for (exp, var) in val:
        if exp == "E5 fusion":
            m = mean(val, exp, var, S)
            if m is not None:
                L.append(f"| {var} | {m:.2f} |")
    L.append("")

    # ---- E4: denoising
    done_den = [s for s in SCENES if s in val.get(("E4 denoising", "GLVN | gauss 1.0"), {})]
    L += ["## E4 denoising before the focus measure", "", f"Scenes: {', '.join(done_den)}", "",
          "| Operator | Filter | Error | Paper method on the same scenes |", "|---|---|---|---|"]
    for (exp, var) in val:
        if exp == "E4 denoising":
            op = var.split(" | ")[0]
            m = mean(val, exp, var, done_den)
            b = mean(val, "paper", op, done_den)
            if m is not None and b is not None:
                L.append(f"| {op} | {var.split(' | ')[1]} | {row_pct(m, b)} | {b:.2f} |")
    L.append("")
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    if not S:
        return

    ops_ok = [op for op in OPS if mean(val, "paper", op, S) is not None
              and mean(val, "E3 sub-plane", op, S) is not None
              and mean(val, "E1 confidence voting", f"{op} | z-score^2", S) is not None]
    # ---- Figure: improvements per operator
    fig, ax = plt.subplots(figsize=(10, 4.6))
    variants = [("Paper method", None, "#666666"),
                ("E1 confidence voting (z-score\u00b2)", ("E1 confidence voting", "{op} | z-score^2"), "#257de0"),
                ("E3 sub-plane depth", ("E3 sub-plane", "{op}"), "#f47230")]
    x = np.arange(len(ops_ok))
    w = 0.26
    for j, (label, key, col) in enumerate(variants):
        ys = [mean(val, "paper", op, S) if key is None else mean(val, key[0], key[1].format(op=op), S) for op in ops_ok]
        bars = ax.bar(x + (j - 1) * (w + 0.02), ys, w, color=col, label=label)
        for b, yv in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, yv * 1.02, f"{yv:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(ops_ok)
    ax.set_ylabel("Mean error of an object pixel [planes]", color=INK)
    ax.set_title(f"Extensions E1 and E3 against the paper's method (b<>com, {len(S)} scenes, 13x13)", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "e1_e3_improvements.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure: coverage curve
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ks = [10, 25, 50, 75, 90, 100]
    for op in OPS:
        ys = [mean(val, "E2 confidence map", f"{op} | most confident {k}%", S) for k in ks]
        if None in ys:
            continue
        ax.plot(ks, ys, color=COLORS[op], marker=MARKERS[op], lw=2, label=op)
    ax.set_xlabel("Share of the object pixels kept, most confident first [%]", color=INK)
    ax.set_ylabel("Mean error of the kept pixels [planes]", color=INK)
    ax.set_title("E2: the confidence map finds the reliable pixels", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.savefig(OUT / "e2_confidence_coverage.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure: planes
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ns = [25, 50, 125, 250]
    for op in OPS:
        ys = [mean(val, "E6 fewer planes", f"{op} | N = {n}", S) for n in ns[:-1]] + [mean(val, "paper", op, S)]
        if None in ys:
            continue
        c2f = mean(val, "E6 coarse-to-fine", f"{op} | 25 + 21 planes", S)
        if c2f is None:
            continue
        ax.plot(ns, ys, color=COLORS[op], marker=MARKERS[op], lw=2, label=op)
        ax.scatter([46], [c2f], marker="*", s=160, color=COLORS[op], edgecolor="white", zorder=4)
    ax.scatter([], [], marker="*", s=160, color=INK2, label="coarse-to-fine (25 + 21)")
    ax.set_xscale("log")
    ax.set_xticks(ns + [46])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Focus maps computed per pixel (number of planes)", color=INK)
    ax.set_ylabel("Mean error of an object pixel [planes]", color=INK)
    ax.set_title("E6: accuracy against the number of planes", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.savefig(OUT / "e6_planes.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure: confidence map example (dices, DCTE)
    ex = OUT / "maps" / "dices_DCTE_confidence.npy"
    if ex.exists():
        conf = np.load(ex).astype(np.float32)
        depth = np.load(OUT / "maps" / "dices_DCTE_depth.npy").astype(np.float64)
        meta = json.loads((ROOT / "data" / "bcom" / "dices" / "metadata.json").read_text())
        gt = np.load(ROOT / "data" / "bcom" / "dices" / "depth_mm.npy")
        z0, z1 = [v * 1000 for v in meta["object_depth_range_m"]]
        N = 250
        z = (z1 - z0) / N * np.arange(1, N + 1) + z0
        gt_idx = (gt - z[0]) / ((z[-1] - z[0]) / (N - 1))
        fg = ~np.isnan(gt)
        err = np.where(fg, np.abs(gt_idx - depth), np.nan)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        panels = [(np.where(fg, depth, np.nan), "Estimated depth [plane]", "viridis", None),
                  (np.where(fg, conf, np.nan), "Confidence (share of the votes)", "Blues", (0, 1)),
                  (err, "|error| [planes]", "inferno", (0, float(np.nanpercentile(err, 98))))]
        for a, (img, title, cmap, lim) in zip(axes, panels):
            im = a.imshow(img, cmap=cmap, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
            a.set_title(title, color=INK)
            a.set_xticks([])
            a.set_yticks([])
            fig.colorbar(im, ax=a, fraction=0.046)
        fig.suptitle("E2 on the dices scene (DCTE, 13x13, Auto-Switch + voting): low confidence where the error is high",
                     color=INK, y=1.04)
        fig.tight_layout()
        fig.savefig(OUT / "e2_confidence_map_dices.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    print("[EXT-REPORT] figures written to results/extensions/")


if __name__ == "__main__":
    main()
