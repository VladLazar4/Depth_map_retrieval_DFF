"""
Part 3 - Voting, All-in-Focus image and 3D Point Cloud (Section 3.E and Algorithm 1 of the paper).
Input : the initial depth map from Part 2 (one plane index per pixel).
Output: the final depth map, the all-in-focus image and the 3D point cloud.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt


# ==============================================================================
# 1. VOTING
# ==============================================================================

def voting_agreement(initial_depth_idx: torch.Tensor, patch_size: int, device=None) -> torch.Tensor:
    """
    Each patch gives one vote for its depth to every pixel it covers.
    Each pixel then keeps the plane with the most votes.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    depth = initial_depth_idx.to(device)
    pad = patch_size // 2

    best_votes = torch.full(depth.shape, -1.0, device=device)  # most votes found so far for each pixel
    best_plane = depth.clone()  # the plane that got those votes

    # we only need the planes that were chosen at least once in Part 2
    for plane in torch.unique(depth).tolist():
        # 1 where the pixel chose this plane, 0 elsewhere
        mask = (depth == plane).float().unsqueeze(0).unsqueeze(0)
        mask = F.pad(mask, (pad, pad, pad, pad), value=0.0)

        # box filter: average of the mask in the s x s window around each pixel
        # = (number of votes for this plane) / (s * s), so a bigger average means more votes
        votes = F.avg_pool2d(mask, kernel_size=patch_size, stride=1).squeeze(0).squeeze(0)

        # keep this plane where it has more votes than the best plane so far
        better = votes > best_votes
        best_votes[better] = votes[better]
        best_plane[better] = plane

    return best_plane.cpu()


# ==============================================================================
# 2. ALL-IN-FOCUS IMAGE
# ==============================================================================

def all_in_focus_image(reconstruction_volume, depth_idx: torch.Tensor) -> torch.Tensor:
    """Each pixel takes its brightness from the refocused image at its own depth (everything sharp)."""
    depth_idx = depth_idx.cpu()
    image = torch.zeros(depth_idx.shape)
    for plane in torch.unique(depth_idx).tolist():
        pixels = depth_idx == plane
        plane_image = torch.as_tensor(reconstruction_volume[plane]).float()
        image[pixels] = plane_image[pixels]
    return image


# ==============================================================================
# 3. 3D POINT CLOUD
# ==============================================================================

def depth_to_points(depth_mm: np.ndarray, intensity: np.ndarray, pixel_size_mm: float):
    """
    Turn the depth map into 3D points: pixel (row i, column j) -> (x, y, z) in mm.
    Background pixels (NaN depth) are skipped. Also returns the brightness of each point (0 to 1).
    """
    H, W = depth_mm.shape
    rows, cols = np.nonzero(~np.isnan(depth_mm))  # object pixels only

    x = (cols - (W - 1) / 2.0) * pixel_size_mm  # centre of the image = (0, 0)
    y = (rows - (H - 1) / 2.0) * pixel_size_mm
    z = depth_mm[rows, cols]
    points = np.stack([x, y, z], axis=1).astype(np.float32)

    values = intensity[rows, cols]
    top = np.percentile(values, 99.5) if values.size > 0 else 1.0
    gray = np.clip(values / (top + 1e-12), 0.0, 1.0)
    return points, gray


def save_point_cloud_ply(points: np.ndarray, gray: np.ndarray, path: Path) -> None:
    """Save the points in a .ply file (can be opened with MeshLab or CloudCompare)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    g = (gray * 255).astype(np.uint8)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    data = np.column_stack([points, g, g, g])  # gray colour: red = green = blue
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        np.savetxt(f, data, fmt=["%.4f", "%.4f", "%.4f", "%d", "%d", "%d"])
    print(f"[INFO] Point cloud ({len(points)} points) saved to: {path}")


def draw_point_cloud(ax, points, gray, title, rng, max_points=30000):
    """Draw one point cloud in a 3D subplot (only a random part of the points, so it stays fast)."""
    if len(points) > max_points:
        keep = rng.choice(len(points), max_points, replace=False)
        points, gray = points[keep], gray[keep]
    ax.scatter(points[:, 0], points[:, 2], points[:, 1], c=gray, cmap="gray", s=1, vmin=0, vmax=1)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("depth z [mm]")
    ax.set_zlabel("y [mm]")
    ax.set_title(title)
    ax.view_init(elev=20, azim=-60)


def plot_point_clouds(gt_points, gt_gray, est_points, est_gray, path: Path, title: str) -> None:
    """Save the ground-truth and the estimated point clouds side by side (like Fig. 9 of the paper)."""
    rng = np.random.default_rng(42)  # fixed seed -> same points drawn every time
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(title, fontsize=13)
    draw_point_cloud(fig.add_subplot(1, 2, 1, projection="3d"), gt_points, gt_gray, "Ground truth", rng)
    draw_point_cloud(fig.add_subplot(1, 2, 2, projection="3d"), est_points, est_gray, "Estimated (DFF + voting)", rng)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[INFO] Point cloud figure saved to: {path}")


# ==============================================================================
# 4. FIGURE: depth maps + all-in-focus image
# ==============================================================================

def save_final_figure(gt_mm, initial_mm, final_mm, all_in_focus, l1_before, l1_after, path: Path, title: str) -> None:
    """Save 4 images: ground truth | before voting | after voting | all-in-focus (like Fig. 10 of the paper)."""
    vmin = float(np.nanmin(gt_mm))
    vmax = float(np.nanmax(gt_mm))
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(title, fontsize=14)

    im0 = axes[0].imshow(gt_mm, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    axes[0].set_title("Ground truth depth [mm]")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(initial_mm, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"Before voting (L1={l1_before:.2f} planes)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(final_mm, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    axes[2].set_title(f"After voting (L1={l1_after:.2f} planes)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    axes[3].imshow(all_in_focus, cmap="gray", origin="lower", vmin=0, vmax=np.percentile(all_in_focus, 99.5))
    axes[3].set_title("All-in-focus image")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[INFO] Figure saved to: {path}")
