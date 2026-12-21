import csv
import time
from pathlib import Path
import cv2
import numpy as np
from numpy.lib import format as np_format
import torch
import os
import matplotlib.pyplot as plt

from utils import compute_l1_error, PaddedVolume, downsample_amplitude, downsample_depth
from typing import Callable, Dict, List, Optional, Tuple
from focus import estimate_depth_map, depth_maps_argmax_and_auto
from voting import (
    voting_agreement,
    all_in_focus_image,
    depth_to_points,
    save_point_cloud_ply,
    plot_point_clouds,
    save_final_figure,
)

from asm_propagator import AngularSpectrumPropagator
from utils import (
    DATA_DIR,
    RESULTS_DIR,
    load_hologram_config,
    load_hologram_data,
    save_amplitude_image,
)

def _normalize_to_uint8(img: np.ndarray, p_low: float = 1.0, p_high: float = 99.5) -> np.ndarray:
    """Normalize a 2D float amplitude array to uint8 [0, 255] using percentile clipping."""
    vmin = np.percentile(img, p_low)
    vmax = np.percentile(img, p_high)
    if vmax <= vmin:
        return np.zeros_like(img, dtype=np.uint8)
    norm = np.clip((img - vmin) / (vmax - vmin), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def run_test_reconstruction(
    data_dir: Path = DATA_DIR / "rook_hologram_data",
    output_dir: Path = RESULTS_DIR / "tests" / "test_reconstruction",
    num_planes: int = 250,
    patch_size: int = 13,
    save_every: int = 25,
    video_size: int = 1024,
    fps: int = 15,
) -> None:
    """
    Propagate the hologram across all Z planes, generate an annotated MP4 video
    of all reconstructed frames, and save individual PNG snapshots every `save_every` frames.
    Also saves ground-truth in-focus masks (as in Fig. 5 of the paper) for verification.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = data_dir / "metadata.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running reconstruction test on device: {device}")

    config = load_hologram_config(config_path)
    H_real, depth_gt = load_hologram_data(config, data_dir, device)

    # Convert ground-truth depth from mm to meters for Fig. 5 in-focus mask verification
    depth_gt_m = (depth_gt / 1000.0).detach().cpu().numpy()

    nx, ny = config.hologram_shape
    propagator = AngularSpectrumPropagator(
        nx=nx,
        ny=ny,
        pixel_pitch=config.pitch_m,
        wavelength=config.wavelength_m,
        device=device,
    )

    z_min, z_max = config.object_depth_range_m
    z_planes = torch.linspace(z_min, z_max, num_planes, device=device)
    dz = (z_max - z_min) / max(num_planes - 1, 1)

    video_path = output_dir / "reconstruction_volume.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(str(video_path), fourcc, fps, (video_size, video_size))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    print(f"[INFO] Starting propagation for {num_planes} planes in [{z_min:.5f}, {z_max:.5f}] m...")

    for i, z_tensor in enumerate(z_planes):
        z_val = z_tensor.item()
        amplitude = propagator.propagate(H_real, z_val)

        # Save PNG snapshot every `save_every` frames (plus the very last frame)
        if i % save_every == 0 or i == num_planes - 1:
            img_path = output_dir / f"frame_{i:03d}_z_{z_val:.5f}m.png"
            save_amplitude_image(amplitude, img_path)

            # Save ground-truth in-focus region mask (Fig. 5 verification)
            in_focus_mask = np.abs(depth_gt_m - z_val) <= (dz * 1.5)
            mask_vis = (in_focus_mask.astype(np.uint8) * 255)
            # Flip vertically to match origin='lower' convention from metadata.json
            mask_vis = np.flipud(mask_vis)
            cv2.imwrite(str(output_dir / f"mask_infocus_{i:03d}_z_{z_val:.5f}m.png"), mask_vis)

            print(f"[INFO] Saved snapshot and in-focus mask for frame {i:03d}/{num_planes - 1} (z={z_val:.5f} m)")

        # Prepare frame for video: move to CPU, flip vertically (origin='lower'), normalize, resize
        amp_np = amplitude.detach().cpu().numpy()
        amp_np = np.flipud(amp_np)
        frame_gray = _normalize_to_uint8(amp_np)
        frame_resized = cv2.resize(frame_gray, (video_size, video_size), interpolation=cv2.INTER_AREA)
        frame_bgr = cv2.cvtColor(frame_resized, cv2.COLOR_GRAY2BGR)

        # Overlay frame index and propagation distance
        label = f"Frame: {i:03d}/{num_planes - 1} | z = {z_val:.5f} m"
        cv2.putText(
            frame_bgr,
            label,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        video_writer.write(frame_bgr)

    video_writer.release()

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"[INFO] Peak VRAM allocated: {peak_mem:.2f} GB")

    elapsed = time.perf_counter() - start_time
    print(f"[INFO] Reconstruction test finished in {elapsed:.2f} s.")
    print(f"[INFO] Video saved to: {video_path}")



    
def paper_z_planes(z_min, z_max, num_planes):
    """Reconstruction distances, Eq. (3) of the paper: z_i = (z_max - z_min) / N * i + z_min, for i = 1..N."""
    i = torch.arange(1, num_planes + 1, dtype=torch.float64)
    return ((z_max - z_min) / num_planes * i + z_min).float()


def to_gray_scale(volume):
    """
    Paper (Sec. 4A): the amplitudes are "converted into gray-scale values" before the focus operators.
    We do it once for the whole focal stack: darkest value -> 0, brightest value -> 255, rounded to
    whole numbers (8-bit gray levels). The same scaling for every plane keeps the brightness
    differences between the planes.
    """
    lo = float(volume.min())
    hi = float(volume.max())
    gray = torch.empty(volume.shape, dtype=torch.float32)
    for i in range(volume.shape[0]):
        gray[i] = torch.round((volume[i] - lo) / (hi - lo) * 255)
    print(f"[INFO] Focal stack converted to gray-scale values 0..255 (like the paper)")
    return gray


def load_or_build_volume(config, H_real, z_planes, downsample, cache_path, device):
    """
    Part 1: refocus the hologram at every distance (the focal stack), shrunk by `downsample`.
    The stack is saved in cache_path the first time, and simply loaded the next times.
    """
    if cache_path.exists():
        print(f"[INFO] Memory-mapping volume from: {cache_path}")
        return torch.from_numpy(np.load(cache_path, mmap_mode="r"))

    num_planes = len(z_planes)
    print(f"[INFO] No cached volume found. Reconstructing {num_planes} planes (downsample x{downsample})...")
    nx, ny = config.hologram_shape
    propagator = AngularSpectrumPropagator(
        nx=nx,
        ny=ny,
        pixel_pitch=config.pitch_m,
        wavelength=config.wavelength_m,
        device=device,
    )
    volume = torch.empty((num_planes, nx // downsample, ny // downsample), dtype=torch.float32, device="cpu")
    for i, z_val in enumerate(z_planes):
        amp = propagator.propagate(H_real, z_val.item())
        volume[i] = downsample_amplitude(amp, downsample).cpu()
        if (i + 1) % 50 == 0 or i == num_planes - 1:
            print(f"[INFO] Propagated plane {i + 1}/{num_planes}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, volume.numpy())
    print(f"[INFO] Downsampled volume cached to: {cache_path}")
    return volume


def otsu_threshold(values, bins=256):
    """Otsu's method: the threshold that best splits the values into a low group and a high group."""
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w_low = np.cumsum(hist)            # number of values below each threshold
    w_high = w_low[-1] - w_low         # number of values above
    sum_low = np.cumsum(hist * centers)
    total = sum_low[-1]
    between = np.zeros(len(centers))
    ok = (w_low > 0) & (w_high > 0)
    between[ok] = (total * w_low[ok] / w_low[-1] - sum_low[ok]) ** 2 / (w_low[ok] * w_high[ok])
    return centers[np.argmax(between)]


def low_variation_mask(volume):
    """
    Foreground mask of the paper (Sec. 4): remove the pixels whose brightness barely changes over
    the focal stack (dark pixels or no light: no depth information). Keep the others.
    Variation = standard deviation of each pixel over the planes, threshold = Otsu's method.
    """
    n = volume.shape[0]
    s = np.zeros(volume.shape[1:])
    s2 = np.zeros(volume.shape[1:])
    for i in range(n):  # plane by plane, to keep memory low
        plane = volume[i].numpy().astype(np.float64)
        s += plane
        s2 += plane * plane
    std = np.sqrt(np.maximum(s2 / n - (s / n) ** 2, 0.0))
    threshold = otsu_threshold(std.ravel())
    keep = std > threshold
    print(f"[INFO] Paper's foreground mask: keeps {100 * keep.mean():.0f}% of the pixels (Otsu threshold = {threshold:.4f})")
    return keep


def check_sizes(volume, gt_np, cache_path):
    """Stop with a clear message if the saved focal stack does not have the size of the ground truth."""
    if tuple(volume.shape[1:]) != gt_np.shape:
        raise ValueError(
            f"Volume size {tuple(volume.shape[1:])} does not match ground truth {gt_np.shape}. "
            f"Delete {cache_path} if it was made with another downsample factor."
        )


def run_test_focus(
    data_dir: Path = DATA_DIR / "rook_hologram_data",
    output_dir: Path = RESULTS_DIR / "tests" / "test_focus",
    volume_cache_path: Optional[Path] = None,
    metrics_path: Path = RESULTS_DIR / "metrics.csv",
    num_planes: int = 250,
    patch_sizes: Optional[List[int]] = None,
    operators: Optional[List[str]] = None,
    downsample: int = 4,
) -> None:
    """
    Test Part 2 (focus operators + auto-switch), without voting.
    For each operator and patch size: compare argmax vs auto-switch,
    write the errors to metrics.csv and save one figure per combination.
    downsample = 4 shrinks 4096 x 4096 to 1024 x 1024 (the paper's resolution).
    """
    if operators is None:
        operators = ["GLVA", "GLVN", "CONT", "GRAT", "LAPD", "DCTE"]  # like the paper; quick test: ["GLVA", "GLVN", "CONT"]
    if patch_sizes is None:
        patch_sizes = [5, 9, 13, 17, 21]  # like Tables 2 and 3 of the paper; quick test: [13]
    if volume_cache_path is None:
        volume_cache_path = RESULTS_DIR / "full_run" / f"focal_stack_ds{downsample}.npy"

    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = data_dir / "metadata.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[INFO] Running Part 2 focus test on: {device} ({gpu_name})")

    config = load_hologram_config(config_path)
    H_real, depth_gt = load_hologram_data(config, data_dir, device)

    z_min, z_max = config.object_depth_range_m
    z_planes = paper_z_planes(z_min, z_max, num_planes)  # Eq. (3) of the paper
    z_mm = z_planes.numpy() * 1000.0

    # Ground truth shrunk the same way as the reconstructions
    gt_np = downsample_depth(depth_gt.detach().cpu().numpy(), downsample)
    fg_mask = ~np.isnan(gt_np)

    base_volume = load_or_build_volume(config, H_real, z_planes, downsample, volume_cache_path, device)
    base_volume = to_gray_scale(base_volume)
    paper_mask = low_variation_mask(base_volume)  # pixels used in the L1 error, like the paper
    # Eq. 7 of the paper divides the error by ALL the pixels (Nx * Ny), not only the object pixels:
    # L1 (Eq. 7) = L1 over the counted pixels x share of the image that is counted
    share_counted = float((paper_mask & ~np.isnan(gt_np)).mean())
    check_sizes(base_volume, gt_np, volume_cache_path)

    vmin = float(np.nanmin(gt_np))
    vmax = float(np.nanmax(gt_np))

    # metrics.csv: one row per operator x patch size x selection rule
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(
            ["operator", "patch_size", "selection", "voting", "resolution", "l1_planes", "l1_mm", "runtime_s", "l1_planes_eq7"]
        )

        for patch_size in patch_sizes:
            reconstruction_volume = PaddedVolume(base_volume, patch_size=patch_size)
            print(f"\n=== PART 2 FOCUS TEST (Patch {patch_size}x{patch_size}, No Voting) ===")

            for op in operators:
                # focus measure computed once, used for argmax and auto-switch (same result as 2 calls of estimate_depth_map)
                t0 = time.perf_counter()
                pred_argmax, pred_switch = depth_maps_argmax_and_auto(reconstruction_volume, op, patch_size, device)
                t_arg = t_sw = time.perf_counter() - t0
                l1_mm_arg, l1_idx_arg = compute_l1_error(pred_argmax, gt_np, z_planes, extra_fg_mask=paper_mask)
                l1_mm_sw, l1_idx_sw = compute_l1_error(pred_switch, gt_np, z_planes, extra_fg_mask=paper_mask)

                print(
                    f"[TEST_FOCUS] {op:<4} s={patch_size:<2} | "
                    f"Argmax L1: {l1_idx_arg:6.2f} idx ({l1_mm_arg:.3f} mm) | "
                    f"Auto-Switch L1: {l1_idx_sw:6.2f} idx ({l1_mm_sw:.3f} mm)"
                )

                res = f"{gt_np.shape[0]}x{gt_np.shape[1]}"
                writer.writerow([op, patch_size, "argmax", "no", res, f"{l1_idx_arg:.4f}", f"{l1_mm_arg:.4f}", f"{t_arg:.2f}", f"{l1_idx_arg * share_counted:.4f}"])
                writer.writerow([op, patch_size, "auto_switch", "no", res, f"{l1_idx_sw:.4f}", f"{l1_mm_sw:.4f}", f"{t_sw:.2f}", f"{l1_idx_sw * share_counted:.4f}"])
                mf.flush()  # keep finished rows on disk even if a later run stops

                # Save 4-panel figure: GT | Argmax | Auto-Switch | Auto-Switch Abs Error
                arg_mm = np.where(fg_mask, z_mm[pred_argmax.numpy()], np.nan)
                sw_mm = np.where(fg_mask, z_mm[pred_switch.numpy()], np.nan)
                err_mm = np.where(fg_mask, np.abs(gt_np - sw_mm), np.nan)

                fig, axes = plt.subplots(1, 4, figsize=(20, 5))
                fig.suptitle(f"Part 2 Test - {op} (Patch {patch_size}x{patch_size}, No Voting)", fontsize=14)

                im0 = axes[0].imshow(gt_np, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
                axes[0].set_title("Ground Truth [mm]")
                fig.colorbar(im0, ax=axes[0], fraction=0.046)

                im1 = axes[1].imshow(arg_mm, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
                axes[1].set_title(f"Argmax (L1={l1_idx_arg:.2f} idx)")
                fig.colorbar(im1, ax=axes[1], fraction=0.046)

                im2 = axes[2].imshow(sw_mm, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
                axes[2].set_title(f"Auto-Switch (L1={l1_idx_sw:.2f} idx)")
                fig.colorbar(im2, ax=axes[2], fraction=0.046)

                err_vmax = float(np.nanpercentile(err_mm, 98)) if np.any(fg_mask) else 1.0
                im3 = axes[3].imshow(err_mm, cmap="inferno", origin="lower", vmin=0.0, vmax=err_vmax)
                axes[3].set_title("Auto-Switch Abs Error [mm]")
                fig.colorbar(im3, ax=axes[3], fraction=0.046)

                for ax in axes:
                    ax.set_xticks([])
                    ax.set_yticks([])

                out_path = output_dir / f"test_focus_{op}_s{patch_size}.png"
                with open(str(out_path), "wb") as f:
                    fig.savefig(f, format="png", bbox_inches="tight", dpi=150)
                plt.close(fig)
                print(f"[INFO] Saved Part 2 test figure to: {out_path}")

    print(f"\n[INFO] All results written to: {metrics_path}")


# ==============================================================================
# PART 3 TEST - VOTING (our versions of Tables 2 and 3 of the paper)
# ==============================================================================

def planes_to_mm(depth_idx, z_mm, fg_mask):
    """Plane index -> depth in mm, with the background set to NaN (for figures and point clouds)."""
    return np.where(fg_mask, z_mm[depth_idx.numpy()], np.nan)


def save_paper_tables(results, operators, patch_sizes, tables_dir):
    """Save the errors like the paper's tables: one row per operator, cell = "argmax/auto-switch"."""
    for voting, name in [("no", "table2_no_voting.csv"), ("yes", "table3_voting.csv")]:
        with open(tables_dir / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["operator"] + [f"{s}x{s}" for s in patch_sizes])
            for op in operators:
                row = [op]
                for s in patch_sizes:
                    e_argmax = results[(op, s, "argmax", voting)]
                    e_auto = results[(op, s, "auto_switch", voting)]
                    row.append(f"{e_argmax:.2f}/{e_auto:.2f}")
                writer.writerow(row)
    print(f"[INFO] Paper-style tables saved to: {tables_dir}")


def run_test_voting(
    data_dir: Path = DATA_DIR / "rook_hologram_data",
    output_dir: Path = RESULTS_DIR / "tests" / "test_voting",
    figures_dir: Path = RESULTS_DIR / "figures",
    metrics_path: Path = RESULTS_DIR / "metrics.csv",
    tables_dir: Path = RESULTS_DIR / "tables",
    volume_cache_path: Optional[Path] = None,
    num_planes: int = 250,
    patch_sizes: Optional[List[int]] = None,
    operators: Optional[List[str]] = None,
    downsample: int = 4,
) -> None:
    """
    Test Part 3 (voting). For each operator and patch size, we compute 4 results:
    argmax / auto-switch, each without and with voting.
    Saves metrics.csv, the paper-style tables, one figure per combination,
    and the depth map + point cloud of the best combination.
    """
    if operators is None:
        operators = ["GLVA", "GLVN", "CONT", "GRAT", "LAPD", "DCTE"]  # like the paper; quick test: ["GLVA", "GLVN", "CONT"]
    if patch_sizes is None:
        patch_sizes = [5, 9, 13, 17, 21]  # like Tables 2 and 3 of the paper; quick test: [13]
    if volume_cache_path is None:
        volume_cache_path = RESULTS_DIR / "full_run" / f"focal_stack_ds{downsample}.npy"

    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running Part 3 voting test on: {device}")

    config = load_hologram_config(data_dir / "metadata.json")
    H_real, depth_gt = load_hologram_data(config, data_dir, device)

    z_min, z_max = config.object_depth_range_m
    z_planes = paper_z_planes(z_min, z_max, num_planes)  # Eq. (3) of the paper
    z_mm = z_planes.numpy() * 1000.0
    gt_np = downsample_depth(depth_gt.detach().cpu().numpy(), downsample)
    fg_mask = ~np.isnan(gt_np)
    pixel_size_mm = config.pitch_m * downsample * 1000.0  # size of one pixel after shrinking

    base_volume = load_or_build_volume(config, H_real, z_planes, downsample, volume_cache_path, device)
    base_volume = to_gray_scale(base_volume)
    paper_mask = low_variation_mask(base_volume)  # pixels used in the L1 error, like the paper
    # Eq. 7 of the paper divides the error by ALL the pixels (Nx * Ny), not only the object pixels:
    # L1 (Eq. 7) = L1 over the counted pixels x share of the image that is counted
    share_counted = float((paper_mask & ~np.isnan(gt_np)).mean())
    check_sizes(base_volume, gt_np, volume_cache_path)

    results = {}  # (operator, patch_size, selection, voting) -> L1 error in planes
    results_eq7 = {}  # same, with the paper's Eq. 7 (divided by all the pixels)
    resolution = f"{gt_np.shape[0]}x{gt_np.shape[1]}"

    # the best combination (auto-switch + voting) is kept for the final figures
    best_l1 = None
    best_name = ""
    best_s = 0
    best_l1_before = 0.0
    best_initial = None
    best_final = None
    best_aif = None

    with open(metrics_path, "w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(["operator", "patch_size", "selection", "voting", "resolution", "l1_planes", "l1_mm", "runtime_s", "l1_planes_eq7"])

        for patch_size in patch_sizes:
            padded = PaddedVolume(base_volume, patch_size=patch_size)
            print(f"\n=== PART 3 VOTING TEST (Patch {patch_size}x{patch_size}) ===")

            for op in operators:
                # Part 2: focus measure computed once, used for argmax and auto-switch
                t0 = time.perf_counter()
                maps = dict(zip(["argmax", "auto_switch"], depth_maps_argmax_and_auto(padded, op, patch_size, device)))
                time_part2 = time.perf_counter() - t0
                for selection in ["argmax", "auto_switch"]:
                    # Part 2: initial depth map
                    initial = maps[selection]
                    time_initial = time_part2

                    # Part 3: voting
                    t0 = time.perf_counter()
                    final = voting_agreement(initial, patch_size=patch_size, device=device)
                    time_total = time_initial + (time.perf_counter() - t0)

                    l1_mm_before, l1_before = compute_l1_error(initial, gt_np, z_planes, extra_fg_mask=paper_mask)
                    l1_mm_after, l1_after = compute_l1_error(final, gt_np, z_planes, extra_fg_mask=paper_mask)
                    results[(op, patch_size, selection, "no")] = l1_before
                    results[(op, patch_size, selection, "yes")] = l1_after
                    results_eq7[(op, patch_size, selection, "no")] = l1_before * share_counted
                    results_eq7[(op, patch_size, selection, "yes")] = l1_after * share_counted
                    writer.writerow([op, patch_size, selection, "no", resolution, f"{l1_before:.4f}", f"{l1_mm_before:.4f}", f"{time_initial:.2f}", f"{l1_before * share_counted:.4f}"])
                    writer.writerow([op, patch_size, selection, "yes", resolution, f"{l1_after:.4f}", f"{l1_mm_after:.4f}", f"{time_total:.2f}", f"{l1_after * share_counted:.4f}"])
                    mf.flush()  # keep finished rows on disk even if the run stops later

                print(
                    f"[TEST_VOTING] {op:<4} s={patch_size:<2} | "
                    f"No voting (argmax/auto): {results[(op, patch_size, 'argmax', 'no')]:6.2f} / {results[(op, patch_size, 'auto_switch', 'no')]:6.2f} | "
                    f"Voting (argmax/auto): {results[(op, patch_size, 'argmax', 'yes')]:6.2f} / {results[(op, patch_size, 'auto_switch', 'yes')]:6.2f}\n"
                    f"                  paper's Eq. 7 -> voting (argmax/auto): {results_eq7[(op, patch_size, 'argmax', 'yes')]:6.2f} / {results_eq7[(op, patch_size, 'auto_switch', 'yes')]:6.2f}"
                )

                # figure for this combination (auto-switch): the last loop iteration was auto_switch
                aif = all_in_focus_image(base_volume, final).numpy()
                save_final_figure(
                    gt_np, planes_to_mm(initial, z_mm, fg_mask), planes_to_mm(final, z_mm, fg_mask), aif,
                    l1_before, l1_after,
                    output_dir / f"test_voting_{op}_s{patch_size}.png",
                    f"Part 3 - {op}, patch {patch_size}x{patch_size}, auto-switch",
                )

                # remember the best auto-switch + voting result
                if best_l1 is None or l1_after < best_l1:
                    best_l1, best_name, best_s, best_l1_before = l1_after, op, patch_size, l1_before
                    best_initial, best_final, best_aif = initial, final, aif

    save_paper_tables(results_eq7, operators, patch_sizes, tables_dir)  # paper's metric, Eq. 7
    (tables_dir / "objects_only").mkdir(parents=True, exist_ok=True)
    save_paper_tables(results, operators, patch_sizes, tables_dir / "objects_only")  # mean over object pixels only

    # final outputs for the best combination: depth map, all-in-focus image and point cloud
    print(f"\n[INFO] Best: {best_name} with patch {best_s}x{best_s} (auto-switch + voting, L1 = {best_l1:.2f} planes)")
    tag = f"{best_name}_s{best_s}"
    best_final_mm = planes_to_mm(best_final, z_mm, fg_mask)
    save_final_figure(
        gt_np, planes_to_mm(best_initial, z_mm, fg_mask), best_final_mm, best_aif, best_l1_before, best_l1,
        figures_dir / f"best_depth_map_{tag}.png",
        f"Best result - {best_name}, patch {best_s}x{best_s}, auto-switch + voting",
    )
    np.save(volume_cache_path.parent / f"final_depth_idx_{tag}.npy", best_final.numpy())

    gt_points, gt_gray = depth_to_points(gt_np, best_aif, pixel_size_mm)
    est_points, est_gray = depth_to_points(best_final_mm, best_aif, pixel_size_mm)
    plot_point_clouds(
        gt_points, gt_gray, est_points, est_gray,
        figures_dir / f"point_cloud_{tag}.png",
        f"3D point cloud - {best_name}, patch {best_s}x{best_s}",
    )
    save_point_cloud_ply(est_points, est_gray, volume_cache_path.parent / f"point_cloud_{tag}.ply")
    print(f"\n[INFO] All results written to: {metrics_path}")
