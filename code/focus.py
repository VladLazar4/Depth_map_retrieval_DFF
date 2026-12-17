import time
from typing import Callable, Dict

import torch
import torch.nn.functional as F

# Global registry for focus measure operators
FOCUS_OPERATORS: Dict[str, Callable[[torch.Tensor, int], torch.Tensor]] = {}


def register_operator(name: str):
    """Decorator to register a new focus measure operator by name."""
    def decorator(fn: Callable[[torch.Tensor, int], torch.Tensor]):
        FOCUS_OPERATORS[name.upper()] = fn
        return fn
    return decorator


# ==============================================================================
# Focus Measure Operators (Extensible via @register_operator)
# Each operator receives a 2D plane (H, W) on the target device and patch_size s,
# returns a 2D focus map of shape (H, W)
# ==============================================================================

@register_operator("GLVA")
def focus_glva(plane: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Gray-Level Variance (GLVA):
    FM(R) = E[R^2] - (E[R])^2 computed over each s x s overlapping patch.
    Like Pertuz's fmeasure.m (FM = std2(Image)), we return the standard deviation, sqrt(FM(R)).
    """
    x = plane.unsqueeze(0).unsqueeze(0)  # (1, 1, H_pad, W_pad) - add 2 dimensions for avg_pool2d functions that expects the format: (batch, nr_ch, H, W)
    mean = F.avg_pool2d(x, kernel_size=patch_size, stride=1)
    mean_sq = F.avg_pool2d(x * x, kernel_size=patch_size, stride=1)
    var = torch.clamp(mean_sq - mean * mean, min=0.0) # In case of small floating point errors
    return torch.sqrt(var).squeeze(0).squeeze(0) # standard deviation, like std2 in Pertuz's code


@register_operator("GLVN")
def focus_glvn(plane: torch.Tensor, patch_size: int, eps: float = 1e-8) -> torch.Tensor:
    """
    Normalized Gray-Level Variance (GLVN):
    FM(R) = Var(R) / (Mean(R) + eps) computed over each s x s overlapping patch.
    """
    x = plane.unsqueeze(0).unsqueeze(0) # (1, 1, H_pad, W_pad)
    mean = F.avg_pool2d(x, kernel_size=patch_size, stride=1)
    mean_sq = F.avg_pool2d(x * x, kernel_size=patch_size, stride=1)
    var = torch.clamp(mean_sq - mean * mean, min=0.0)
    return (var / (mean + eps)).squeeze(0).squeeze(0) # squeeze - discard redundant dimensions added at the beginning


@register_operator("CONT_img")  # whole-image version (kept to compare); the paper version is below
def focus_cont(plane: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Image Contrast (CONT):
    Computes local 8-neighborhood absolute intensity differences C(x, y),
    then aggregates over each s x s overlapping patch.
    """
    # 1. Compute 8-neighborhood contrast map on the plane
    x = plane.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    x_pad1 = F.pad(x, (1, 1, 1, 1), mode="replicate").squeeze(0).squeeze(0) # 1-pixel border for 8-neighbors, replicate => copy border values
    H, W = plane.shape

    contrast_map = torch.zeros_like(plane)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            # we consider (dx,dy) neghhbors for all pixels in the plane 
            # [linie_start : linie_final, col_start : col_final]
            neighbor = x_pad1[1 + dy : H + 1 + dy, 1 + dx : W + 1 + dx]
            contrast_map += torch.abs(plane - neighbor)

    # avg_pool2d is equivalent to sum over s x s up to a constant factor (s^2)
    fm = F.avg_pool2d(contrast_map.unsqueeze(0).unsqueeze(0), kernel_size=patch_size, stride=1)
    return fm.squeeze(0).squeeze(0)

@register_operator("GRAT_img")  # whole-image version (kept to compare); the paper version is below
def focus_grat(plane: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Thresholded Absolute Gradient (GRAT) - gradient family:
    G = max(|Ix|, |Iy|), then the mean of the non-zero G values in each s x s patch.
    """
    # differences between neighbour pixels (horizontal and vertical)
    Ix = torch.zeros_like(plane)
    Iy = torch.zeros_like(plane)
    Ix[:, :-1] = plane[:, 1:] - plane[:, :-1]
    Iy[:-1, :] = plane[1:, :] - plane[:-1, :]
    G = torch.maximum(Ix.abs(), Iy.abs())

    # keep only the pixels where the gradient is not zero (threshold = 0)
    keep = (G > 0).float()
    G_sum = F.avg_pool2d((G * keep).unsqueeze(0).unsqueeze(0), kernel_size=patch_size, stride=1)
    count = F.avg_pool2d(keep.unsqueeze(0).unsqueeze(0), kernel_size=patch_size, stride=1)
    fm = G_sum / (count + 1e-12)  # mean of the kept gradients
    return fm.squeeze(0).squeeze(0)


@register_operator("LAPD_img")  # whole-image version (kept to compare); the paper version is below
def focus_lapd(plane: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Diagonal Laplacian (LAPD) - Laplacian family:
    sum of |second derivative| in 4 directions (horizontal, vertical, 2 diagonals),
    then averaged over each s x s patch.
    """
    d = 1.0 / (2.0 ** 0.5)  # the diagonal kernels are divided by sqrt(2) (longer distance)
    k_horizontal = [[0, 0, 0], [-1, 2, -1], [0, 0, 0]]
    k_vertical = [[0, -1, 0], [0, 2, 0], [0, -1, 0]]
    k_diagonal_1 = [[0, 0, d], [0, -2 * d, 0], [d, 0, 0]]
    k_diagonal_2 = [[d, 0, 0], [0, -2 * d, 0], [0, 0, d]]
    kernels = torch.tensor([k_horizontal, k_vertical, k_diagonal_1, k_diagonal_2], dtype=plane.dtype, device=plane.device)
    kernels = kernels.unsqueeze(1)  # shape (4, 1, 3, 3) as expected by conv2d

    x = plane.unsqueeze(0).unsqueeze(0)
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")  # 1-pixel border so the output keeps the same size
    responses = F.conv2d(x, kernels)  # one response map per kernel: (1, 4, H, W)
    lap = responses.abs().sum(dim=1, keepdim=True)  # add the 4 directions
    fm = F.avg_pool2d(lap, kernel_size=patch_size, stride=1)
    return fm.squeeze(0).squeeze(0)


@register_operator("DCTE_img")  # whole-image version (kept to compare); the paper version is below
def focus_dcte(plane, patch_size, eps=1e-8):
    """
    DCT Energy Ratio (DCTE), like Pertuz's fmeasure.m: for every 8x8 window, the energy of the AC
    DCT coefficients divided by the energy of the DC coefficient, then the mean over the s x s patch.
    For the (orthonormal) DCT, AC energy / DC energy = variance / mean^2 of the 8x8 window.
    """
    x = plane.unsqueeze(0).unsqueeze(0)
    x8 = F.pad(x, (3, 4, 3, 4))  # 8x8 window around each pixel (zeros outside, like nlfilter)
    mean = F.avg_pool2d(x8, kernel_size=8, stride=1)
    mean_sq = F.avg_pool2d(x8 * x8, kernel_size=8, stride=1)
    var = torch.clamp(mean_sq - mean * mean, min=0.0)
    ratio = var / (mean * mean + eps)
    fm = F.avg_pool2d(ratio, kernel_size=patch_size, stride=1)  # mean over the s x s patch
    return fm.squeeze(0).squeeze(0)


# ==============================================================================
# ESTIMATE DEPTH MAP
# ==============================================================================


# ---------------------------------------------------------------------------------------------
# Operators computed on each patch separately, like the paper: d = argmax FM(R_{i,m,n})
# (Eq. 5 and Algorithm 1). The paper's list of operators is the one of Pertuz's MATLAB toolbox
# (fmeasure.m), so inside a patch we use the same rules as that code:
#   CONT : 3x3 contrast with nlfilter (zeros outside the patch), then the mean over the patch
#   GRAT : first differences; the last row / column keep the raw values (Ix = Image; Iy = Image ...)
#   LAPD : 4 Laplacian kernels with imfilter 'replicate' (edge pixels copied), then the mean
#   DCTE : DCT energy ratio on 8x8 windows with nlfilter (zeros outside the patch), then the mean
# GLVA and GLVN do not use neighbour pixels, so they are the same in both versions.
# Doing this with loops over all patches would take days, so we use box sums (integral images):
# the sum of any rectangle of a map is 4 look-ups, for every patch at once.
# We checked these against slow, literal per-patch versions for s = 5, 9, 13, 17, 21 (same values).
# Input: one zero-padded plane (H + 2p, W + 2p) with p = s // 2. Output: (H, W).
# ---------------------------------------------------------------------------------------------

def integral(x):
    """Integral image with a zero first row and column: I[r, c] = sum of x[:r, :c]."""
    return F.pad(x.double().cumsum(0).cumsum(1), (1, 0, 1, 0))


def rect_sum(I, r, h, c, w, nr, nc):
    """Sums of h x w rectangles, top-left corners (r..r+nr-1, c..c+nc-1), from the integral image I."""
    return (I[r + h:r + h + nr, c + w:c + w + nc] - I[r:r + nr, c + w:c + w + nc]
            - I[r + h:r + h + nr, c:c + nc] + I[r:r + nr, c:c + nc])


@register_operator("CONT")
def focus_cont_patch(plane, patch_size):
    """CONT on each patch: mean of sum |x_q - x_p| over the 8 neighbours q; a neighbour outside the patch counts as 0."""
    s = patch_size
    x = plane.double()
    Hp, Wp = x.shape
    H, W = Hp - 2 * (s // 2), Wp - 2 * (s // 2)
    I_x = integral(x)
    total = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            # |x[i+dy, j+dx] - x[i, j]| for every pixel of the padded plane
            shifted = torch.zeros_like(x)
            shifted[max(0, -dy):Hp - max(0, dy), max(0, -dx):Wp - max(0, dx)] = \
                x[max(0, dy):Hp - max(0, -dy), max(0, dx):Wp - max(0, -dx)]
            diff = (shifted - x).abs()
            # patch pixels whose neighbour (dy, dx) is still inside the patch
            h, w = s - abs(dy), s - abs(dx)
            r_off, c_off = max(0, -dy), max(0, -dx)
            inside = rect_sum(integral(diff), r_off, h, c_off, w, H, W)
            # the others are compared with a 0 outside the patch: |0 - x_p| = x_p (gray values are >= 0)
            outside = rect_sum(I_x, 0, s, 0, s, H, W) - rect_sum(I_x, r_off, h, c_off, w, H, W)
            total = total + inside + outside
    return (total / (s * s)).float()


@register_operator("GRAT")
def focus_grat_patch(plane, patch_size):
    """GRAT on each patch: max(|Ix|, |Iy|), the last row / column keep the raw values; mean of the non-zero values."""
    s = patch_size
    x = plane.double()
    H, W = x.shape[0] - 2 * (s // 2), x.shape[1] - 2 * (s // 2)
    dx = torch.zeros_like(x)
    dy = torch.zeros_like(x)
    dx[:, :-1] = x[:, 1:] - x[:, :-1]
    dy[:-1, :] = x[1:, :] - x[:-1, :]
    parts = [
        (torch.maximum(dx.abs(), dy.abs()), 0, s - 1, 0, s - 1),  # inside the patch
        (torch.maximum(dx.abs(), x.abs()), s - 1, 1, 0, s - 1),   # last row: Iy = raw value
        (torch.maximum(x.abs(), dy.abs()), 0, s - 1, s - 1, 1),   # last column: Ix = raw value
        (x.abs(), s - 1, 1, s - 1, 1),                            # bottom-right corner: both raw
    ]
    total, count = 0.0, 0.0
    for M, r_off, h, c_off, w in parts:
        total = total + rect_sum(integral(M), r_off, h, c_off, w, H, W)
        count = count + rect_sum(integral((M != 0).double()), r_off, h, c_off, w, H, W)
    fm = torch.where(count > 0, total / count.clamp(min=1), torch.zeros_like(total))
    return fm.float()


def fold_kernel(K, top, bottom, left, right):
    """Kernel seen by a pixel on the patch edge with 'replicate': the taps outside go to the edge pixel."""
    K = K.clone()
    if top:
        K[1, :] += K[0, :]
        K[0, :] = 0
    if bottom:
        K[1, :] += K[2, :]
        K[2, :] = 0
    if left:
        K[:, 1] += K[:, 0]
        K[:, 0] = 0
    if right:
        K[:, 1] += K[:, 2]
        K[:, 2] = 0
    return K


LAPD_KERNELS = [
    torch.tensor([[0, 0, 0], [-1, 2, -1], [0, 0, 0]], dtype=torch.float64),
    torch.tensor([[0, -1, 0], [0, 2, 0], [0, -1, 0]], dtype=torch.float64),
    torch.tensor([[0, 0, -1], [0, 2, 0], [-1, 0, 0]], dtype=torch.float64) / 2 ** 0.5,
    torch.tensor([[-1, 0, 0], [0, 2, 0], [0, 0, -1]], dtype=torch.float64) / 2 ** 0.5,
]


@register_operator("LAPD")
def focus_lapd_patch(plane, patch_size):
    """LAPD on each patch (imfilter 'replicate'): mean of |F1| + |F2| + |F3| + |F4| over the patch."""
    s = patch_size
    x = plane.double()[None, None]
    H, W = plane.shape[0] - 2 * (s // 2), plane.shape[1] - 2 * (s // 2)
    # 3 kinds of rows / columns in a patch: first, middle, last -> (offset, size, first?, last?)
    kinds = [(0, 1, True, False), (1, s - 2, False, False), (s - 1, 1, False, True)]
    total = 0.0
    for r_off, h, top, bottom in kinds:
        for c_off, w, left, right in kinds:
            kernels = torch.stack([fold_kernel(K, top, bottom, left, right) for K in LAPD_KERNELS])[:, None]
            resp = F.conv2d(F.pad(x, (1, 1, 1, 1)), kernels)[0].abs().sum(0)  # |F1|+|F2|+|F3|+|F4|
            total = total + rect_sum(integral(resp), r_off, h, c_off, w, H, W)
    return (total / (s * s)).float()


@register_operator("DCTE")
def focus_dcte_patch(plane, patch_size):
    """
    DCTE on each patch (nlfilter 8x8, zeros outside the patch): mean of the DCT energy ratio.
    For a window of 64 values (zeros included): AC energy / DC energy = 64 * Q / S^2 - 1,
    S = sum of the values, Q = sum of the squares (the window part outside the patch is 0).
    """
    s = patch_size
    x = plane.double()
    H, W = x.shape[0] - 2 * (s // 2), x.shape[1] - 2 * (s // 2)
    I1, I2 = integral(x), integral(x * x)

    def ratio(S, Q):
        return torch.where(S > 0, 64.0 * Q / (S * S).clamp(min=1e-12) - 1.0, torch.zeros_like(S))

    def span(u):  # rows (or columns) of the 8x8 window of patch position u (u-3 .. u+4), cut at the patch edge
        a, b = max(0, u - 3), min(s - 1, u + 4)
        return a, b - a + 1

    cut = [u for u in range(s) if u - 3 < 0 or u + 4 > s - 1]  # windows cut by the patch edge
    full = [u for u in range(s) if u not in cut]                 # windows fully inside the patch (s >= 8)
    total = 0.0
    # 1) cut in both directions: one map per (u, v)
    for u in cut:
        a, h = span(u)
        for v in cut:
            b, w = span(v)
            total = total + ratio(rect_sum(I1, a, h, b, w, H, W), rect_sum(I2, a, h, b, w, H, W))
    if full:
        n, f0 = len(full), full[0] - 3
        # 2) rows cut, columns full: ratio map over all window starts, then a running sum along the columns
        for u in cut:
            a, h = span(u)
            R = ratio(rect_sum(I1, a, h, f0, 8, H, W + n - 1), rect_sum(I2, a, h, f0, 8, H, W + n - 1))
            Rc = F.pad(R.cumsum(1), (1, 0))
            total = total + Rc[:, n:n + W] - Rc[:, :W]
        # 3) rows full, columns cut
        for v in cut:
            b, w = span(v)
            R = ratio(rect_sum(I1, f0, 8, b, w, H + n - 1, W), rect_sum(I2, f0, 8, b, w, H + n - 1, W))
            Rc = F.pad(R.cumsum(0), (0, 0, 1, 0))
            total = total + Rc[n:n + H, :] - Rc[:H, :]
        # 4) full in both directions: box sum of the 8x8 ratio map
        R = ratio(rect_sum(I1, f0, 8, f0, 8, H + n - 1, W + n - 1), rect_sum(I2, f0, 8, f0, 8, H + n - 1, W + n - 1))
        total = total + rect_sum(integral(R), 0, n, 0, n, H, W)
    return (total / (s * s)).float()


def depth_maps_argmax_and_auto(reconstruction_volume, operator_name, patch_size, device=None):
    """
    Same result as estimate_depth_map(..., "argmax") and estimate_depth_map(..., "auto_switch"),
    but the focus measure of each plane is computed only once and used for both (like Algorithm 1:
    FM(R_i) for i = 1..N, then the mean and the selection). estimate_depth_map computes it 3 times
    (1 pass for argmax, 2 for auto-switch), which is slow with the per-patch operators.
    Needs the N focus maps in memory (about 1 GB for 250 x 1024 x 1024).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fm_fn = FOCUS_OPERATORS[operator_name]
    start_time = time.perf_counter()
    with torch.no_grad():
        fm = torch.stack([fm_fn(reconstruction_volume[i].to(device), patch_size).cpu()
                          for i in range(reconstruction_volume.shape[0])])
        argmax_idx = fm.argmax(0)                            # classical DFF
        auto_idx = (fm - fm.mean(0)).abs().argmax(0)         # auto-switch, Eq. 6
    print(f"[INFO] Part 2 | Operator={operator_name} | Patch={patch_size}x{patch_size} | argmax + auto-switch in {time.perf_counter() - start_time:.2f} s")
    return argmax_idx, auto_idx


def estimate_depth_map(
    reconstruction_volume: torch.Tensor,
    operator_name: str,
    patch_size: int = 13,
    selection_mode: str = "auto_switch",
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Estimate the initial pixel-wise depth map (plane indices) from the 3D amplitude volume.

    Args:
        reconstruction_volume: 3D tensor (N, H, W) of reconstructed amplitudes (CPU or GPU).
        operator_name: Focus measure operator name (e.g., 'GLVA', 'GLVN', 'CONT').
        patch_size: Sliding window size s (odd integer, e.g., 5, 9, 13, 17, 21).
        selection_mode: 'argmax' (classical DFF) or 'auto_switch' (Madali et al., 2023).
        device: Target compute device (defaults to CUDA if available).

    Returns:
        depth_idx: 2D int64 tensor (H, W) with optimal plane index in [0, N-1] on CPU.
    """
    op_key = operator_name.upper()
    if op_key not in FOCUS_OPERATORS:
        available = ", ".join(sorted(FOCUS_OPERATORS.keys()))
        raise ValueError(f"Unknown focus operator '{operator_name}'. Available: {available}")

    if selection_mode not in ("argmax", "auto_switch"):
        raise ValueError(f"Invalid selection_mode '{selection_mode}'. Use 'argmax' or 'auto_switch'.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fm_fn = FOCUS_OPERATORS[op_key]
    num_planes, H_pad, W_pad = reconstruction_volume.shape
    H_out = H_pad - patch_size + 1
    W_out = W_pad - patch_size + 1
    start_time = time.perf_counter()

    print(
        f"[INFO] Part 2 | Operator={op_key} | Patch={patch_size}x{patch_size} | "
        f"Selection={selection_mode} | Device={device}"
    )

    with torch.no_grad():
        if selection_mode == "argmax":
            # Single pass: find argmax_i FM(R_{i,m,n})
            best_score = torch.full((H_out, W_out), -float("inf"), dtype=torch.float32, device=device) # create a tensor of size (H_out, W_out) filled with -inf values
            best_idx = torch.zeros((H_out, W_out), dtype=torch.int64, device=device) # create a tensor of size (H_out, W_out) filled with 0 values

            for i in range(num_planes):
                plane_i = reconstruction_volume[i].to(device, non_blocking=True)
                fm_i = fm_fn(plane_i, patch_size)

                mask = fm_i > best_score
                best_score[mask] = fm_i[mask]
                best_idx[mask] = i

        else: # Auto-Switch

            # Compute mean focus value across all N planes: d_bar = (1/N) * sum_i FM_i
            fm_sum = torch.zeros((H_out, W_out), dtype=torch.float32, device=device)
            for i in range(num_planes):
                plane_i = reconstruction_volume[i].to(device, non_blocking=True)
                fm_sum += fm_fn(plane_i, patch_size)
            fm_mean = fm_sum / float(num_planes) # d_bar

            # Find argmax_i |d_bar - FM(R_{i,m,n})|
            max_dev = torch.full((H_out, W_out), -float("inf"), dtype=torch.float32, device=device)
            best_idx = torch.zeros((H_out, W_out), dtype=torch.int64, device=device)

            for i in range(num_planes):
                plane_i = reconstruction_volume[i].to(device, non_blocking=True)
                fm_i = fm_fn(plane_i, patch_size)
                dev_i = torch.abs(fm_mean - fm_i)

                mask = dev_i > max_dev
                max_dev[mask] = dev_i[mask]
                best_idx[mask] = i

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time
    print(f"[INFO] Part 2 completed in {elapsed:.2f} s.")
    return best_idx.cpu()