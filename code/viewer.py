"""
Interactive viewer of the depth-from-focus pipeline (Khadija Gaizi)
===================================================================

    bash run.sh viewer --data bcom/dices      (or --data rook, bcom/cars, ...)

Needs the focal stack of the scene, written by `bash run.sh test_voting --data ...` (results/.../full_run/).

What it shows
-------------
* Top row: ground-truth depth | estimated depth | absolute error, for the operator, patch size, selection rule
  (argmax / Auto-Switch) and voting chosen in the toolbar. The status line gives the L1 error per object pixel,
  the paper's Eq. 7 value and the value the paper reports for the same setting.
* Click any pixel: the FOCUS CURVE of its s x s patch over all planes is drawn (bottom right), with the mean over
  the planes (the "speckle level"), the plane argmax picks, the plane Auto-Switch picks, the plane after voting
  and the true depth. This is the paper's whole idea on one plot: a textured patch PEAKS at its depth, a smooth
  patch DIPS there, and Auto-Switch catches both.
* Slider: scroll through the reconstruction planes; the pixels whose true depth is that plane are highlighted.
"""
import argparse
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
import torch
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from evaluate import paper_z_planes, to_gray_scale, low_variation_mask
from focus import FOCUS_OPERATORS
from utils import DATA_DIR, RESULTS_DIR, apply_zero_padding, downsample_depth, load_hologram_config
from voting import voting_agreement

OPERATORS = ["GLVA", "GLVN", "CONT", "GRAT", "LAPD", "DCTE"]
PATCHES = [5, 9, 13, 17, 21]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paper, Tables 2 (voting "no") and 3 ("yes"), (argmax, auto-switch) for s = 5, 9, 13, 17, 21
PAPER = {
    "no": {"GRAT": [(33.7, 27.24), (17.71, 8.34), (12.43, 5.27), (10.73, 4.29), (9.86, 4.01)],
           "LAPD": [(31.73, 23.33), (16.44, 7.57), (11.93, 4.91), (10.63, 4.11), (9.96, 3.89)],
           "DCTE": [(29.53, 29.38), (14.83, 14.11), (9.5, 9.08), (8.23, 8.04), (7.92, 7.8)],
           "CONT": [(15.78, 5.89), (11.79, 2.79), (11.0, 2.25), (10.78, 2.21), (10.85, 2.29)],
           "GLVA": [(15.89, 6.88), (10.69, 3.25), (9.23, 2.98), (8.34, 3.22), (7.71, 3.54)],
           "GLVN": [(15.52, 13.41), (9.03, 5.16), (7.99, 3.94), (7.55, 3.95), (7.34, 4.22)]},
    "yes": {"GRAT": [(32.04, 23.24), (13.53, 4.88), (9.35, 3.13), (7.81, 2.83), (7.22, 2.85)],
            "LAPD": [(29.82, 19.01), (12.74, 4.57), (9.11, 3.0), (7.66, 2.77), (7.13, 2.8)],
            "DCTE": [(28.16, 28.08), (13.35, 13.08), (8.95, 8.84), (7.99, 7.96), (7.91, 7.92)],
            "CONT": [(14.24, 3.77), (10.24, 1.61), (9.39, 1.54), (8.76, 1.63), (8.38, 1.88)],
            "GLVA": [(14.31, 4.15), (10.03, 1.72), (8.78, 1.91), (7.92, 2.38), (7.06, 2.89)],
            "GLVN": [(12.82, 10.94), (8.22, 3.6), (7.51, 2.99), (7.32, 3.29), (7.23, 3.68)]},
}


# ==============================================================================
# Data
# ==============================================================================

class SceneData:
    """Focal stack (gray-scale 0..255), ground truth in planes and the counted-pixel mask of one scene."""

    def __init__(self, data: str, num_planes: int = 250):
        if data == "rook":
            data_dir, res_dir, ds = DATA_DIR / "rook_hologram_data", RESULTS_DIR / "rook", 4
        else:                                   # "bcom/dices"
            scene = data.split("/")[-1]
            data_dir, res_dir, ds = DATA_DIR / "bcom" / scene, RESULTS_DIR / "bcom" / scene, 1
        stack = res_dir / "full_run" / f"focal_stack_ds{ds}.npy"
        if not stack.exists():
            raise SystemExit(f"No focal stack at {stack}.\nRun first: bash run.sh test_voting --data "
                             f"{'rook' if data == 'rook' else 'bcom'}")
        self.name = data
        config = load_hologram_config(data_dir / "metadata.json")
        gt_mm = np.load(data_dir / config.depth_file).astype(np.float32)
        if ds > 1:
            gt_mm = downsample_depth(gt_mm, ds)
        z_min, z_max = config.object_depth_range_m
        self.z_mm = paper_z_planes(z_min, z_max, num_planes).numpy() * 1000.0
        self.dz_mm = (self.z_mm[-1] - self.z_mm[0]) / (num_planes - 1)
        self.gt_mm = gt_mm
        self.gt_idx = (gt_mm - self.z_mm[0]) / self.dz_mm
        self.volume = to_gray_scale(torch.from_numpy(np.load(stack, mmap_mode="r")))
        self.mask = low_variation_mask(self.volume) & ~np.isnan(gt_mm)
        self.share = float(self.mask.mean())
        self.N = num_planes

    def l1(self, depth_idx):
        d = np.asarray(depth_idx, dtype=np.float64)
        e = float(np.mean(np.abs(self.gt_idx[self.mask] - d[self.mask])))
        return e, e * self.dz_mm, e * self.share   # planes, mm, Eq. 7

    def focus_curve(self, op, s, m, n):
        """FM of the s x s patch centred on (m, n) in every plane (the patch alone, as in Eq. 5)."""
        fn = FOCUS_OPERATORS[op]
        p = s // 2
        out = np.empty(self.N)
        with torch.no_grad():
            for i in range(self.N):
                plane = apply_zero_padding(self.volume[i], s)
                out[i] = float(fn(plane[m:m + s, n:n + s].contiguous(), s).reshape(-1)[0])
        return out


# ==============================================================================
# GUI
# ==============================================================================

class Viewer:
    def __init__(self, root, sd: SceneData):
        self.root, self.sd = root, sd
        self.cache = {}            # (op, s) -> (argmax map, auto-switch map)
        self.vote_cache = {}       # (op, s, selection) -> voted map
        self.depth = None
        self.pixel = None
        root.title(f"Depth from focus viewer - {sd.name}")

        bar = ttk.Frame(root, padding=6)
        bar.pack(side=tk.TOP, fill=tk.X)
        self.op = tk.StringVar(value="GLVN")
        self.s = tk.StringVar(value="13")
        self.sel = tk.StringVar(value="auto_switch")
        self.vote = tk.BooleanVar(value=True)
        for label, var, values, w in [("Operator", self.op, OPERATORS, 7), ("Patch", self.s, [str(p) for p in PATCHES], 4),
                                      ("Selection", self.sel, ["argmax", "auto_switch"], 11)]:
            ttk.Label(bar, text=label).pack(side=tk.LEFT, padx=(8, 2))
            ttk.Combobox(bar, textvariable=var, values=values, width=w, state="readonly").pack(side=tk.LEFT)
        ttk.Checkbutton(bar, text="Voting", variable=self.vote).pack(side=tk.LEFT, padx=8)
        self.btn = ttk.Button(bar, text="Compute depth map", command=self.compute)
        self.btn.pack(side=tk.LEFT, padx=8)
        ttk.Button(bar, text="Save figure", command=self.save).pack(side=tk.LEFT)
        self.status = tk.StringVar(value="Choose a setting and press 'Compute depth map'. Click a pixel for its focus curve.")
        ttk.Label(root, textvariable=self.status, padding=(10, 0)).pack(side=tk.TOP, anchor="w")

        self.fig = Figure(figsize=(14, 8.2), dpi=90)
        gs = self.fig.add_gridspec(2, 3, height_ratios=[1, 1])
        self.ax_gt = self.fig.add_subplot(gs[0, 0])
        self.ax_est = self.fig.add_subplot(gs[0, 1])
        self.ax_err = self.fig.add_subplot(gs[0, 2])
        self.ax_plane = self.fig.add_subplot(gs[1, 0])
        self.ax_curve = self.fig.add_subplot(gs[1, 1:])
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_click)

        sl = ttk.Frame(root, padding=6)
        sl.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(sl, text="Reconstruction plane").pack(side=tk.LEFT)
        self.plane = tk.IntVar(value=sd.N // 2)
        ttk.Scale(sl, from_=0, to=sd.N - 1, variable=self.plane, orient=tk.HORIZONTAL,
                  command=lambda _v: self.draw_plane()).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        self.vmin, self.vmax = np.nanmin(sd.gt_mm), np.nanmax(sd.gt_mm)
        self.ax_gt.imshow(sd.gt_mm, cmap="viridis", vmin=self.vmin, vmax=self.vmax)
        self.ax_gt.set_title("Ground truth depth [mm]")
        for ax in (self.ax_gt, self.ax_est, self.ax_err, self.ax_plane):
            ax.set_xticks([])
            ax.set_yticks([])
        self.ax_curve.set_title("Click a pixel to see its focus curve")
        self.draw_plane()
        self.fig.tight_layout()

    # ---------------------------------------------------------------- depth map
    def compute(self):
        op, s, sel, vote = self.op.get(), int(self.s.get()), self.sel.get(), self.vote.get()
        self.btn.state(["disabled"])
        self.status.set(f"Computing {op} {s}x{s} on {DEVICE} (all {self.sd.N} planes)...")

        def work():
            if (op, s) not in self.cache:
                fn = FOCUS_OPERATORS[op]
                with torch.no_grad():
                    fm = torch.stack([fn(apply_zero_padding(self.sd.volume[i].to(DEVICE), s), s).cpu()
                                      for i in range(self.sd.N)])
                    self.cache[(op, s)] = (fm.argmax(0), (fm - fm.mean(0)).abs().argmax(0))
                del fm
            d = self.cache[(op, s)][0 if sel == "argmax" else 1]
            if vote:
                key = (op, s, sel)
                if key not in self.vote_cache:
                    self.vote_cache[key] = voting_agreement(d, patch_size=s, device=DEVICE)
                d = self.vote_cache[key]
            self.root.after(0, lambda: self.show(d.numpy(), op, s, sel, vote))

        threading.Thread(target=work, daemon=True).start()

    def show(self, depth, op, s, sel, vote):
        self.depth, self.setting = depth, (op, s, sel, vote)
        sd = self.sd
        est_mm = np.where(~np.isnan(sd.gt_mm), sd.z_mm[depth], np.nan)
        err = np.where(sd.mask, np.abs(sd.gt_idx - depth), np.nan)
        self.ax_est.clear()
        self.ax_est.imshow(est_mm, cmap="viridis", vmin=self.vmin, vmax=self.vmax)
        self.ax_est.set_title(f"Estimate: {op} {s}x{s} {sel}{' + voting' if vote else ''}")
        self.ax_err.clear()
        self.ax_err.imshow(err, cmap="inferno", vmin=0, vmax=float(np.nanpercentile(err, 98)))
        self.ax_err.set_title("|error| [planes], counted pixels")
        for ax in (self.ax_est, self.ax_err):
            ax.set_xticks([])
            ax.set_yticks([])
        e, mm, eq7 = sd.l1(depth)
        pv = PAPER["yes" if vote else "no"][op][PATCHES.index(s)][0 if sel == "argmax" else 1]
        self.status.set(f"L1 per object pixel = {e:.2f} planes ({mm:.3f} mm) | Eq. 7 (all pixels) = {eq7:.2f} | "
                        f"paper, same setting = {pv:.2f}")
        self.btn.state(["!disabled"])
        if self.pixel is not None:
            self.draw_curve(*self.pixel)
        self.mark()
        self.canvas.draw_idle()

    # ---------------------------------------------------------------- focus curve
    def on_click(self, event):
        if event.inaxes not in (self.ax_gt, self.ax_est, self.ax_err, self.ax_plane) or event.xdata is None:
            return
        n, m = int(round(event.xdata)), int(round(event.ydata))
        H, W = self.sd.gt_mm.shape
        if 0 <= m < H and 0 <= n < W:
            self.pixel = (m, n)
            self.draw_curve(m, n)
            self.mark()
            self.canvas.draw_idle()

    def draw_curve(self, m, n):
        op, s = self.op.get(), int(self.s.get())
        if self.depth is not None:
            op, s = self.setting[0], self.setting[1]
        sd = self.sd
        c = sd.focus_curve(op, s, m, n)
        mean = c.mean()
        i_arg = int(np.argmax(c))
        i_sw = int(np.argmax(np.abs(c - mean)))
        ax = self.ax_curve
        ax.clear()
        ax.plot(np.arange(sd.N), c, color="#257de0", lw=1.6, label=f"{op} of the {s}x{s} patch")
        ax.axhline(mean, color="#666666", ls="--", lw=1, label="mean over the planes (speckle level)")
        ax.axvline(i_arg, color="#f47230", lw=1.5, label=f"argmax: plane {i_arg}")
        ax.axvline(i_sw, color="#008a17", lw=1.5, ls="-.", label=f"Auto-Switch: plane {i_sw}")
        gt = sd.gt_idx[m, n]
        if not np.isnan(gt):
            ax.axvline(gt, color="#191919", lw=2, ls=":", label=f"true depth: plane {gt:.1f}")
        if self.depth is not None and self.setting[3]:
            ax.axvline(self.depth[m, n], color="#6a4ce2", lw=1.2, label=f"after voting: plane {self.depth[m, n]}")
        kind = "peak" if c[i_sw] > mean else "dip"
        ax.set_title(f"Focus curve at pixel (row {m}, col {n}): Auto-Switch finds a {kind}"
                     f"{'' if sd.mask[m, n] else '  [pixel not counted: background or no variation]'}")
        ax.set_xlabel("Reconstruction plane")
        ax.set_ylabel("Focus measure")
        ax.legend(fontsize=8, frameon=False, loc="best")
        ax.grid(alpha=0.3)

    # ---------------------------------------------------------------- plane slider
    def draw_plane(self):
        i = int(self.plane.get())
        sd = self.sd
        ax = self.ax_plane
        ax.clear()
        ax.imshow(sd.volume[i].numpy(), cmap="gray", vmin=0, vmax=255)
        infocus = np.abs(sd.gt_idx - i) <= 1.5
        overlay = np.zeros(infocus.shape + (4,))
        overlay[infocus] = (1.0, 0.45, 0.2, 0.55)
        ax.imshow(overlay)
        ax.set_title(f"Plane {i}: z = {sd.z_mm[i]:.3f} mm (orange: true depth here)")
        ax.set_xticks([])
        ax.set_yticks([])
        self.mark()
        self.canvas.draw_idle()

    def mark(self):
        for ax in (self.ax_gt, self.ax_est, self.ax_err, self.ax_plane):
            for ln in list(ax.lines):
                ln.remove()
            if self.pixel is not None:
                ax.plot([self.pixel[1]], [self.pixel[0]], marker="+", color="red", markersize=14, mew=2)

    def save(self):
        out = RESULTS_DIR / "figures" / f"viewer_{self.sd.name.replace('/', '_')}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(out, dpi=130, bbox_inches="tight")
        self.status.set(f"Saved {out.relative_to(RESULTS_DIR.parent)}")


def main():
    ap = argparse.ArgumentParser(description="Interactive depth-from-focus viewer")
    ap.add_argument("--data", default="bcom/dices", help="rook, or bcom/<scene> (cars, dices, piano, table, woods)")
    args = ap.parse_args()
    sd = SceneData(args.data)
    root = tk.Tk()
    Viewer(root, sd)
    root.mainloop()


if __name__ == "__main__":
    main()
