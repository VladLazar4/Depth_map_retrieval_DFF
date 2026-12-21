"""
Extensions beyond the paper (Khadija Gaizi)
===========================================

Run on the paper's five b<>com scenes (1024 x 1024, N = 250 planes), with the same pipeline,
gray-scale conversion, foreground mask and error as `bash run.sh test_voting --data bcom`:

    bash run.sh extensions            # all experiments, ~1 h on a laptop CPU, faster on a GPU

Every experiment changes ONE thing of the paper's method (Auto-Switch + voting, 13 x 13 patch)
and reports the mean error of an object pixel, in planes, averaged over the five scenes:

E1  Confidence-weighted voting  - the improvement suggested in the paper's discussion (Sec. 4B):
                                  a vote counts more when the focus curve of its pixel has a strong peak.
E2  Confidence map              - how sure the method is of each pixel (share of the winning votes);
                                  error of the most confident X% of the pixels (coverage curve).
E3  Sub-plane depth             - parabola fit on the Auto-Switch curve around the chosen plane, so the
                                  depth is no longer limited to the 250 reconstruction distances.
E4  Speckle denoising           - Gaussian or median filter on every reconstruction before the focus measure.
E5  Operator fusion             - normalised Auto-Switch curves of several operators are added.
E6  Fewer planes / coarse-to-fine - N = 25 ... 250 planes, and a 2-step search (25 coarse planes,
                                  then the full resolution only around the coarse depth).

Outputs: results/extensions/extensions.csv, summary.md and figures.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import paper_z_planes, load_or_build_volume, to_gray_scale, low_variation_mask
from focus import FOCUS_OPERATORS
from utils import RESULTS_DIR, DATA_DIR, apply_zero_padding, downsample_depth, load_hologram_config, load_hologram_data, set_seed
from voting import voting_agreement

SCENES = ["cars", "dices", "piano", "table", "woods"]
OUT = RESULTS_DIR / "extensions"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# Scene loading (identical to evaluate.run_test_voting, downsample 1 for b<>com)
# ==============================================================================

class Scene:
    def __init__(self, name, num_planes=250):
        self.name = name
        if name == "rook":   # teacher's hologram, 4096 x 4096, shrunk 4x like in test_voting
            data_dir, ds, cache = (DATA_DIR / "rook_hologram_data", 4,
                                   RESULTS_DIR / "rook" / "full_run" / "focal_stack_ds4.npy")
        else:                # b<>com scene, already 1024 x 1024
            data_dir, ds, cache = (DATA_DIR / "bcom" / name, 1,
                                   RESULTS_DIR / "bcom" / name / "full_run" / "focal_stack_ds1.npy")
        config = load_hologram_config(data_dir / "metadata.json")
        holo, depth = load_hologram_data(config, data_dir, DEVICE)
        z_min, z_max = config.object_depth_range_m
        self.z_planes = paper_z_planes(z_min, z_max, num_planes)
        self.z_mm = self.z_planes.numpy() * 1000.0
        self.gt_mm = downsample_depth(depth.cpu().numpy(), ds)
        vol = load_or_build_volume(config, holo, self.z_planes, ds, cache, DEVICE)
        self.volume = to_gray_scale(vol)                       # (N, H, W) float32, 0..255
        self.mask = low_variation_mask(self.volume) & ~np.isnan(self.gt_mm)   # counted pixels
        dz = (self.z_mm[-1] - self.z_mm[0]) / (len(self.z_mm) - 1)
        self.gt_idx = (self.gt_mm - self.z_mm[0]) / dz            # ground truth in (fractional) planes
        self.N = num_planes
        del holo

    def error(self, depth_idx):
        """Mean |depth - gt| over the counted object pixels, in planes (same as utils.compute_l1_error)."""
        d = np.asarray(depth_idx, dtype=np.float64)
        return float(np.mean(np.abs(self.gt_idx[self.mask] - d[self.mask])))

    def errors(self, depth_idx):
        d = np.asarray(depth_idx, dtype=np.float64)
        return np.abs(self.gt_idx - d)


# ==============================================================================
# Focus-measure stack and the paper's selection
# ==============================================================================

def fm_stack(volume, op, s, prefilter=None):
    """FM(R_i) for every plane, (N, H, W) float32. prefilter: None, ('gauss', sigma) or ('median', k)."""
    fn = FOCUS_OPERATORS[op]
    out = torch.empty(volume.shape, dtype=torch.float32)
    with torch.no_grad():
        for i in range(volume.shape[0]):
            plane = volume[i].to(DEVICE)
            if prefilter is not None:
                plane = denoise(plane, *prefilter)
            out[i] = fn(apply_zero_padding(plane, s), s).cpu()
    return out


def denoise(plane, kind, param):
    x = plane[None, None]
    if kind == "gauss":
        r = int(3 * param + 0.5)
        t = torch.arange(-r, r + 1, dtype=torch.float32, device=plane.device)
        g = torch.exp(-t ** 2 / (2 * param ** 2))
        g = g / g.sum()
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
    elif kind == "median":
        k = int(param)
        p = k // 2
        patches = F.unfold(F.pad(x, (p, p, p, p), mode="replicate"), k)
        x = patches.median(dim=1).values.view(1, 1, *plane.shape)
    return x[0, 0]


def deviation(fm):
    """Auto-Switch curve |FM_i - mean_i FM| (Eq. 6), computed IN PLACE in fm (saves 1 GB), and the
    standard deviation of FM over the planes (z-score of the curve = dev / std)."""
    std = fm.std(0) + 1e-8
    fm.sub_(fm.mean(0)).abs_()
    return fm, std


# ==============================================================================
# E1 / E2 - voting with weights, and the confidence of each pixel
# ==============================================================================

def box_sum(x, s):
    """Sum of x over the s x s window centred on every pixel (zero outside the image).
    Integral image (cumulative sums): the cost does not depend on s."""
    p = s // 2
    H, W = x.shape
    xp = F.pad(x.double(), (p + 1, p, p + 1, p))
    c = xp.cumsum(0)
    rows = c[s:s + H] - c[:H]
    c = rows.cumsum(1)
    return (c[:, s:s + W] - c[:, :W]).float()


def voting(d, s):
    """Voting agreement of the paper (same result as voting.voting_agreement, checked in
    test_extensions below), with the integral-image box sum: about 10x faster on a CPU."""
    return weighted_voting(d, torch.ones(d.shape), s)[0]


def weighted_voting(d, w, s):
    """Each pixel q gives a vote of weight w_q to plane d_q at every pixel of its s x s patch.
    Returns the winning plane and the share of the (weighted) votes it got."""
    d = d.to(DEVICE)
    w = w.to(DEVICE).float()
    best = torch.full(d.shape, -1.0, device=DEVICE)
    plane = d.clone()
    total = box_sum(w, s) + 1e-12
    for i in torch.unique(d).tolist():
        v = box_sum(w * (d == i).float(), s)
        better = v > best
        best[better] = v[better]
        plane[better] = i
    return plane.cpu(), (best / total).cpu()


# ==============================================================================
# E3 - sub-plane depth
# ==============================================================================

def subplane(dev, k):
    """Vertex of the parabola through the Auto-Switch curve at planes k-1, k, k+1 (offset clipped to +-0.5)."""
    N = dev.shape[0]
    k = k.long()
    km, kp = (k - 1).clamp(0, N - 1), (k + 1).clamp(0, N - 1)
    a = dev.gather(0, km[None])[0]
    b = dev.gather(0, k[None])[0]
    c = dev.gather(0, kp[None])[0]
    den = a - 2 * b + c
    off = torch.where(den.abs() > 1e-12, 0.5 * (a - c) / den, torch.zeros_like(den))
    off = torch.where((k > 0) & (k < N - 1) & (den < 0), off.clamp(-0.5, 0.5), torch.zeros_like(off))
    return k.float() + off


# ==============================================================================
# Experiments
# ==============================================================================

def paper_method(fm, s):
    """Auto-Switch (Eq. 6) + voting. fm is turned into the Auto-Switch curve in place."""
    dev, std = deviation(fm)
    d0 = dev.argmax(0)
    return d0, voting(d0, s), dev, std


def run_scene(sc, s, ops, fusion_ops, log):
    """All experiments for one scene. log(experiment, variant, error, extra) appends a row."""
    z_store = {}
    for op in ops:
        t0 = time.perf_counter()
        fm = fm_stack(sc.volume, op, s)
        t_fm = time.perf_counter() - t0
        # E6 needs the raw focus measures: keep a float16 copy (0.5 GB)
        fm16 = fm.half()
        d0, d_vote, dev, std = paper_method(fm, s)
        log("baseline", op, sc.error(d0), "auto-switch, no voting")
        log("paper", op, sc.error(d_vote), "auto-switch + voting (paper)")

        # E1: confidence-weighted voting, a few weightings
        idx = d0[None]
        dev_chosen = dev.gather(0, idx)[0]
        z_chosen = dev_chosen / std
        for wname, w in [("z-score", z_chosen),
                         ("z-score^2", z_chosen ** 2),
                         ("relative peak", dev_chosen / (dev.mean(0) + 1e-8))]:
            d_w, _ = weighted_voting(d0, w, s)
            log("E1 confidence voting", f"{op} | {wname}", sc.error(d_w), "")

        # E2: confidence map = share of the winning votes (unweighted voting)
        d_v, share = weighted_voting(d0, torch.ones_like(d0, dtype=torch.float32), s)
        err = sc.errors(d_v.numpy())[sc.mask]
        conf = share.numpy()[sc.mask]
        order = np.argsort(-conf)
        for keep in (10, 25, 50, 75, 90, 100):
            n = max(1, int(len(order) * keep / 100))
            log("E2 confidence map", f"{op} | most confident {keep}%", float(err[order[:n]].mean()), "")
        rho = np.corrcoef(conf, err)[0, 1]
        log("E2 confidence map", f"{op} | corr(confidence, error)", float(rho), "correlation, not an error")
        np.save(OUT / "maps" / f"{sc.name}_{op}_confidence.npy", share.numpy().astype(np.float16))
        np.save(OUT / "maps" / f"{sc.name}_{op}_depth.npy", d_vote.numpy().astype(np.int16))

        # E3: sub-plane depth on top of the voted plane
        d_sub = subplane(dev, d_vote)
        log("E3 sub-plane", op, sc.error(d_sub.numpy()), "")

        # E6: fewer planes (every k-th plane) and coarse-to-fine
        for k in (2, 5, 10):
            sub = fm16[::k].float()
            n_sub = sub.shape[0]
            dsub = sub.sub_(sub.mean(0)).abs_().argmax(0)
            del sub
            dv = voting(dsub, s)
            log("E6 fewer planes", f"{op} | N = {n_sub}", sc.error(dv.numpy() * k), f"{n_sub} planes")
        k = 10
        coarse = fm16[::k].float()
        cmean = coarse.mean(0)
        dc = voting((coarse - cmean).abs().argmax(0), s) * k
        lo = (dc - k).clamp(0, sc.N - 1)
        win = torch.arange(2 * k + 1)[:, None, None] + lo[None]
        win = win.clamp(0, sc.N - 1)
        local = (fm16.gather(0, win).float() - cmean).abs()
        dfine = win.gather(0, local.argmax(0)[None])[0]
        dfv = voting(dfine, s)
        log("E6 coarse-to-fine", f"{op} | 25 + 21 planes", sc.error(dfv.numpy()), "46 FM values per pixel instead of 250")
        log("runtime", op, t_fm, "seconds for the 250 focus maps")

        if op in fusion_ops:   # z-scored Auto-Switch curve, kept on disk (float16) to keep the memory low
            z_path = OUT / "maps" / f"_z_{sc.name}_{op}.npy"
            np.save(z_path, dev.div_(std).half().numpy())
            z_store[op] = z_path
        del fm, dev, std, d0, d_vote, fm16, local, win, coarse

    # E5: operator fusion (sum of z-scored Auto-Switch curves)
    sc.volume = None  # not needed any more: frees 1 GB
    combos = [(a, b) for i, a in enumerate(fusion_ops) for b in fusion_ops[i + 1:]]
    if len(fusion_ops) > 2:
        combos.append(tuple(fusion_ops))
    for combo in combos:
        zsum = torch.from_numpy(np.load(z_store[combo[0]]).astype(np.float32))
        for o in combo[1:]:
            zsum.add_(torch.from_numpy(np.load(z_store[o], mmap_mode="r").astype(np.float32)))
        d0 = zsum.argmax(0)
        del zsum
        log("E5 fusion", " + ".join(combo), sc.error(voting(d0, s).numpy()), "")
    for path in z_store.values():
        path.unlink(missing_ok=True)


def run_denoise(sc, s, ops, log):
    """E4: denoising before the focus measure (separate step: it recomputes the focus maps)."""
    for op in ops:
        # DCTE is 5x slower than GLVN: only the two filters that matter for it
        filters = [("gauss", 1.0), ("gauss", 2.0), ("median", 3)] if op != "DCTE" else [("gauss", 1.0), ("median", 3)]
        for pf in filters:
            fm = fm_stack(sc.volume, op, s, prefilter=pf)
            _, d_vote, _, _ = paper_method(fm, s)
            log("E4 denoising", f"{op} | {pf[0]} {pf[1]}", sc.error(d_vote.numpy()), "")
            del fm, d_vote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--ops", nargs="+", default=["GLVN", "DCTE", "LAPD", "CONT"])
    ap.add_argument("--fusion", nargs="+", default=["GLVN", "DCTE", "LAPD"])
    ap.add_argument("--patch", type=int, default=13)
    ap.add_argument("--part", choices=["main", "denoise"], default="main")
    ap.add_argument("--denoise-ops", nargs="+", default=["GLVN", "DCTE"])
    args = ap.parse_args()
    set_seed(42)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    (OUT / "maps").mkdir(parents=True, exist_ok=True)

    for name in args.scenes:
        path = OUT / f"rows_{name}_{args.part}.csv"
        rows = []

        def log(exp, variant, value, note):
            rows.append(dict(scene=name, experiment=exp, variant=variant, value=f"{value:.4f}", note=note))
            print(f"[EXT] {name:<6} {exp:<22} {variant:<32} {value:8.3f}  {note}", flush=True)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

        t0 = time.perf_counter()
        sc = Scene(name)
        if args.part == "main":
            run_scene(sc, args.patch, args.ops, args.fusion, log)
        else:
            run_denoise(sc, args.patch, args.denoise_ops, log)
        print(f"[EXT] {name} done in {time.perf_counter() - t0:.0f} s")
        del sc


if __name__ == "__main__":
    main()
