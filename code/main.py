import argparse
import csv
import json
import time
from pathlib import Path
import torch
import numpy as np

from asm_propagator import AngularSpectrumPropagator
from focus import estimate_depth_map
from evaluate import run_test_focus, run_test_reconstruction, run_test_voting, save_paper_tables, low_variation_mask, paper_z_planes, to_gray_scale
from voting import (
    voting_agreement,
    all_in_focus_image,
    depth_to_points,
    save_point_cloud_ply,
    plot_point_clouds,
    save_final_figure,
)
from utils import (
    DATA_DIR,
    RESULTS_DIR,
    load_hologram_config,
    load_hologram_data,
    set_seed,
    PaddedVolume,
    downsample_amplitude,
    downsample_depth,
    compute_l1_error,
)


def run_full_pipeline(
    data_dir: Path = DATA_DIR / "rook_hologram_data",
    output_dir: Path = RESULTS_DIR / "full_run",
    num_planes: int = 250, # as mentioned in the paper
    patch_size: int = 13, # 13 is the optimal patch size found in the paper - we should experiment with more values (same as in table 2)
    operator_name: str = "CONT", # choose the desired operator for part 2
    downsample: int = 4, # 4096 x 4096 -> 1024 x 1024, the resolution used in the paper
    figures_dir: Path = RESULTS_DIR / "figures",
) -> None:
    """Run the full DFF holographic depth retrieval pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = data_dir / "metadata.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running full pipeline on device: {device}")

    config = load_hologram_config(config_path)
    H_real, depth_gt = load_hologram_data(config, data_dir, device)

    nx, ny = config.hologram_shape
    propagator = AngularSpectrumPropagator(
        nx=nx,
        ny=ny,
        pixel_pitch=config.pitch_m,
        wavelength=config.wavelength_m,
        device=device,
    )

    z_min, z_max = config.object_depth_range_m
    z_planes = paper_z_planes(z_min, z_max, num_planes).to(device)  # Eq. (3) of the paper

    # pad = patch_size // 2
    # padded_nx = nx + 2 * pad
    # padded_ny = ny + 2 * pad

    # Pre-allocate reconstruction volume on CPU RAM to avoid GPU OOM at 4096x4096x250 (~16.8 GB) - may need do downsample
    out_nx, out_ny = nx // downsample, ny // downsample
    print(f"[INFO] Pre-allocating reconstruction volume ({num_planes}, {out_nx}, {out_ny}) in CPU RAM (downsample x{downsample})...")
    reconstruction_volume = torch.empty((num_planes, out_nx, out_ny), dtype=torch.float32, device="cpu")

    start_time = time.perf_counter()
    for i, z_tensor in enumerate(z_planes):
        # Angular spectrum reconstruction
        amp = propagator.propagate(H = H_real, z = z_tensor.item())
        reconstruction_volume[i] = downsample_amplitude(amp, downsample).cpu()
        if (i + 1) % 50 == 0 or i == num_planes - 1:
            print(f"[INFO] Propagated plane {i + 1}/{num_planes}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"[INFO] Part 1 (ASM Reconstruction) completed in {time.perf_counter() - start_time:.2f} s.")

    # Save volume for Part 2 or pass directly to Part 2 & Part 3 functions
    volume_path = output_dir / f"focal_stack_ds{downsample}.npy"
    np.save(volume_path, reconstruction_volume.numpy())
    print(f"[INFO] Reconstruction volume saved to: {volume_path}")
    reconstruction_volume = to_gray_scale(reconstruction_volume)  # like the paper, before the focus operators

    # Part 2 - Focus Measure Operators & Auto-Switch Selection

    # Apply zero-padding
    padded_volume = PaddedVolume(reconstruction_volume, patch_size=patch_size)
    initial_depth_idx = estimate_depth_map(
        reconstruction_volume=padded_volume,
        operator_name=operator_name,
        patch_size=patch_size,
        selection_mode="auto_switch",
        device=device,
    )

    initial_depth_path = output_dir / "initial_depth_idx.npy"
    np.save(initial_depth_path, initial_depth_idx.numpy())
    print(f"[INFO] Initial depth map saved to: {initial_depth_path}")

    # Part 3 - Voting Agreement, All-in-Focus Image & 3D Point Cloud
    start_time = time.perf_counter()
    final_depth_idx = voting_agreement(initial_depth_idx, patch_size=patch_size, device=device)
    print(f"[INFO] Part 3 (Voting) completed in {time.perf_counter() - start_time:.2f} s.")

    final_depth_path = output_dir / "final_depth_idx.npy"
    np.save(final_depth_path, final_depth_idx.numpy())
    print(f"[INFO] Final depth map saved to: {final_depth_path}")

    all_in_focus = all_in_focus_image(reconstruction_volume, final_depth_idx).numpy()
    np.save(output_dir / "all_in_focus.npy", all_in_focus)

    # Compare with the ground truth (shrunk the same way), object pixels only
    gt_mm = downsample_depth(depth_gt.detach().cpu().numpy(), downsample)
    fg_mask = ~np.isnan(gt_mm)
    z_mm = z_planes.cpu().numpy() * 1000.0
    paper_mask = low_variation_mask(reconstruction_volume)  # pixels used in the L1 error, like the paper
    l1_mm_before, l1_before = compute_l1_error(initial_depth_idx, gt_mm, z_planes.cpu(), extra_fg_mask=paper_mask)
    l1_mm_after, l1_after = compute_l1_error(final_depth_idx, gt_mm, z_planes.cpu(), extra_fg_mask=paper_mask)
    share_counted = float((paper_mask & ~np.isnan(gt_mm)).mean())  # paper's Eq. 7 divides by all the pixels
    print(f"[RESULT] {operator_name}, patch {patch_size}x{patch_size}, auto-switch")
    print(f"[RESULT] L1 before voting: {l1_before:.2f} planes ({l1_mm_before:.3f} mm)")
    print(f"[RESULT] L1 after voting:  {l1_after:.2f} planes ({l1_mm_after:.3f} mm)")
    print(f"[RESULT] Paper's Eq. 7 (divided by all pixels): before {l1_before * share_counted:.2f}, after {l1_after * share_counted:.2f} planes")

    initial_mm = np.where(fg_mask, z_mm[initial_depth_idx.numpy()], np.nan)
    final_mm = np.where(fg_mask, z_mm[final_depth_idx.numpy()], np.nan)
    save_final_figure(
        gt_mm, initial_mm, final_mm, all_in_focus, l1_before, l1_after,
        figures_dir / f"full_run_{operator_name}_s{patch_size}.png",
        f"Full pipeline - {operator_name}, patch {patch_size}x{patch_size}, auto-switch + voting",
    )

    # 3D point cloud: estimated vs. ground truth
    pixel_size_mm = config.pitch_m * downsample * 1000.0
    gt_points, gt_gray = depth_to_points(gt_mm, all_in_focus, pixel_size_mm)
    est_points, est_gray = depth_to_points(final_mm, all_in_focus, pixel_size_mm)
    plot_point_clouds(
        gt_points, gt_gray, est_points, est_gray,
        figures_dir / f"full_run_point_cloud_{operator_name}_s{patch_size}.png",
        f"3D point cloud - {operator_name}, patch {patch_size}x{patch_size}",
    )
    save_point_cloud_ply(est_points, est_gray, output_dir / "point_cloud.ply")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Holographic Depth-from-Focus (DFF) Pipeline")
    parser.add_argument(
        "mode",
        nargs="?",
        default="full",
        choices=["full", "test_reconstruction", "test_focus", "test_voting"],
        help="Execution mode: 'full', 'test_reconstruction', 'test_focus', or 'test_voting'.",
    )
    parser.add_argument(
        "--data",
        default="rook",
        help="Dataset: rook (default, teacher's dataset in data/rook_hologram_data) or "
             "bcom (the paper's five scenes from b<>com, see data/bcom/download_bcom.py).",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=None,
        help="Shrink factor before scoring. Default: automatic, to work at about 1024 x 1024 "
             "like the paper (rook: 4, bcom: 1).",
    )
    return parser.parse_args()


def auto_downsample(data_dir: Path) -> int:
    """Shrink factor to get about 1024 x 1024 (e.g. 4096 // 1024 = 4)."""
    with open(data_dir / "metadata.json", "r", encoding="utf-8") as f:
        width = json.load(f)["hologram_shape"][0]
    return max(1, width // 1024)


def run_mode(mode, data_dir, out, downsample):
    """Run one mode on one scene. Results go to the folder out."""
    volume_cache = out / "full_run" / f"focal_stack_ds{downsample}.npy"
    print(f"[INFO] Scene: {data_dir.name} | downsample x{downsample} | results in: {out}")

    if mode == "test_reconstruction":
        run_test_reconstruction(data_dir=data_dir, output_dir=out / "tests" / "test_reconstruction")
    elif mode == "test_focus":
        run_test_focus(
            data_dir=data_dir, output_dir=out / "tests" / "test_focus", volume_cache_path=volume_cache,
            metrics_path=out / "metrics.csv", downsample=downsample,
        )
    elif mode == "test_voting":
        run_test_voting(
            data_dir=data_dir, output_dir=out / "tests" / "test_voting", figures_dir=out / "figures",
            metrics_path=out / "metrics.csv", tables_dir=out / "tables", volume_cache_path=volume_cache,
            downsample=downsample,
        )
    else:
        run_full_pipeline(
            data_dir=data_dir, output_dir=out / "full_run", downsample=downsample, figures_dir=out / "figures",
        )


def average_scenes(scene_names, out, make_tables):
    """Average the metrics.csv of all scenes, like the paper (its errors are averages over its scenes)."""
    sums = {}  # (operator, patch_size, selection, voting) -> [sum l1_planes, sum l1_mm, sum l1_planes_eq7, count]
    for name in scene_names:
        with open(out / name / "metrics.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["operator"], int(row["patch_size"]), row["selection"], row["voting"])
                if key not in sums:
                    sums[key] = [0.0, 0.0, 0.0, 0]
                sums[key][0] += float(row["l1_planes"])
                sums[key][1] += float(row["l1_mm"])
                sums[key][2] += float(row["l1_planes_eq7"])
                sums[key][3] += 1

    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["operator", "patch_size", "selection", "voting", "num_scenes", "l1_planes", "l1_mm", "l1_planes_eq7"])
        for key, (l1_planes, l1_mm, l1_eq7, n) in sums.items():
            writer.writerow(list(key) + [n, f"{l1_planes / n:.4f}", f"{l1_mm / n:.4f}", f"{l1_eq7 / n:.4f}"])

    if make_tables:
        operators = list(dict.fromkeys(key[0] for key in sums))
        patch_sizes = list(dict.fromkeys(key[1] for key in sums))
        results_eq7 = {key: v[2] / v[3] for key, v in sums.items()}   # paper's metric (Eq. 7)
        results = {key: v[0] / v[3] for key, v in sums.items()}       # mean over object pixels only
        (out / "tables" / "objects_only").mkdir(parents=True, exist_ok=True)
        save_paper_tables(results_eq7, operators, patch_sizes, out / "tables")
        save_paper_tables(results, operators, patch_sizes, out / "tables" / "objects_only")
    print(f"[INFO] Average over {len(scene_names)} scenes written to: {out / 'metrics.csv'}")


if __name__ == "__main__":
    set_seed()
    args = parse_args()

    # a dataset is either one scene (metadata.json inside, like the rook)
    # or a folder of scenes (like data/bcom/cars, data/bcom/dices, ...)
    if args.data == "rook_hologram_data":  # the folder name also works
        args.data = "rook"
    data_dir = DATA_DIR / ("rook_hologram_data" if args.data == "rook" else args.data)
    if (data_dir / "metadata.json").exists():
        scenes = [data_dir]
    else:
        scenes = sorted(p.parent for p in data_dir.glob("*/metadata.json"))
    if not scenes:
        raise SystemExit(f"[ERROR] Dataset not found: {data_dir} (expected a metadata.json, or scene folders with one)")

    # each dataset gets its own results folder: results/rook/ (teacher's dataset), results/bcom/, ...
    out = RESULTS_DIR / args.data
    print(f"[INFO] Dataset: {args.data} | {len(scenes)} scene(s) | results in: {out}")

    for scene_dir in scenes:
        downsample = args.downsample if args.downsample is not None else auto_downsample(scene_dir)
        scene_out = out if len(scenes) == 1 else out / scene_dir.name
        run_mode(args.mode, scene_dir, scene_out, downsample)

    if len(scenes) > 1 and args.mode in ["test_focus", "test_voting"]:
        average_scenes([p.name for p in scenes], out, make_tables=(args.mode == "test_voting"))
