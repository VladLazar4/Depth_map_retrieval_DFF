"""
Download a few frames of the paper's scenes (b<>com holographic video dataset) and convert them to our format.

The paper (Madali et al. 2023) used the scenes cars, dices, piano, table and woods from b<>com.
They are public (research use only) at https://hologram-repository.labs.b-com.com/#/holographic-videos
Each scene is one 13 GB zip, so this script only downloads the frames we need (~47 MB each)
using HTTP range requests, instead of the whole zip.

Cite: A. Gilles, P. Gioia, N. Madali, A. E. Rhammad, L. Morin, "Open access dataset of holographic videos
for codec analysis and machine learning applications", QoMEX 2023.

For every scene it writes data/bcom/<scene>/ with hologram.npy, depth_mm.npy, metadata.json
(same format as our other datasets): green channel (532 nm), centre crop 1024 x 1024, 6.4 um pitch.

Run from the project root:
    bash run.sh download_bcom                    # 1 frame (frame 1) of all 5 scenes
    bash run.sh download_bcom --scenes dices     # only one scene
    bash run.sh download_bcom --frame 150        # another frame
Then:  bash run.sh test_voting --data bcom    (runs every scene, then averages them like the paper)
"""
import argparse, io, json, struct, sys, zlib
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # project root
sys.path.insert(0, str(ROOT / "code"))
BASE_URL = "https://hologram-repository.labs.b-com.com/videos/{s}/{s}-1920x1080.zip"
SCENES = ["cars", "dices", "piano", "table", "woods"]
CROP = 1024


def read_range(url, start, end):
    """Download bytes [start, end] (inclusive) of a file on the server."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError("server did not accept the range request")
        return r.read()


def file_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def list_zip(url):
    """Read the zip's table of contents (zip64) from the end of the file: {name: (method, csize, offset)}."""
    size = file_size(url)
    tail = read_range(url, size - 65536, size - 1)
    i = tail.rfind(b"PK\x06\x06")                      # zip64 end of central directory
    if i >= 0:
        cd_size, cd_off = struct.unpack("<QQ", tail[i + 40:i + 56])
    else:                                              # small (normal) zip
        i = tail.rfind(b"PK\x05\x06")
        cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    cd = read_range(url, cd_off, cd_off + cd_size - 1)
    entries, p = {}, 0
    while cd[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10:p + 12])[0]
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        n, m, k = struct.unpack("<HHH", cd[p + 28:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + n].decode()
        e = p + 46 + n
        while e < p + 46 + n + m:                     # zip64 extra field holds the big numbers
            tag, ln = struct.unpack("<HH", cd[e:e + 4])
            if tag == 1:
                q = e + 4
                if usize == 0xFFFFFFFF: usize = struct.unpack("<Q", cd[q:q + 8])[0]; q += 8
                if csize == 0xFFFFFFFF: csize = struct.unpack("<Q", cd[q:q + 8])[0]; q += 8
                if off == 0xFFFFFFFF: off = struct.unpack("<Q", cd[q:q + 8])[0]
            e += 4 + ln
        entries[name] = (method, csize, off)
        p += 46 + n + m + k
    return entries


def get_file(url, entry):
    """Download and unzip one file from inside the zip."""
    method, csize, off = entry
    head = read_range(url, off, off + 29)
    n, m = struct.unpack("<HH", head[26:30])
    data = read_range(url, off + 30 + n + m, off + 30 + n + m + csize - 1)
    return data if method == 0 else zlib.decompress(data, -15)


def mat_var(f, name):
    """Read a variable from a Matlab v7.3 file (h5py). Matlab arrays come transposed."""
    d = f[name][()]
    if d.dtype.names and "real" in d.dtype.names:
        d = d["real"] + 1j * d["imag"]
    return np.asarray(d).T


def check_sign(holo, depth_mm, objects, pitch, lam):
    """Return True if the hologram must be conjugated to refocus with +z (our propagator's convention).
    For both signs: a quick depth from focus (30 planes, 8x8 blocks, GLVN + auto-switch), compared
    with the true depth. The right sign gives a much smaller error."""
    import torch, torch.nn.functional as F
    from asm_propagator import AngularSpectrumPropagator
    prop = AngularSpectrumPropagator(CROP, CROP, pitch, lam, torch.device("cpu"))
    pool = lambda a: F.avg_pool2d(torch.as_tensor(a, dtype=torch.float32)[None, None], 8)[0, 0].numpy()
    obj = objects.astype(np.float32)
    frac = pool(obj)                                                  # share of object pixels in each block
    gt_block = pool(np.where(objects, depth_mm, 0)) / np.maximum(frac, 1e-6)
    good = frac > 0.9                                                 # blocks that are (almost) all object
    zs = np.linspace(np.percentile(depth_mm[objects], 1), np.percentile(depth_mm[objects], 99), 30)
    err = {}
    for conj in (False, True):
        H = torch.from_numpy((np.conj(holo) if conj else holo).astype(np.complex64))
        fm = []
        for z in zs:
            a = prop.propagate(H, z / 1000).numpy()
            mean = pool(a)
            fm.append((pool(a * a) - mean * mean) / (mean + 1e-8))    # GLVN of each 8x8 block
        fm = np.array(fm)
        best = np.abs(fm - fm.mean(0)).argmax(0)                      # auto-switch
        err[conj] = float(np.median(np.abs(zs[best] - gt_block)[good]))
    print(f"  sign check (median depth error): as saved {err[False]:.2f} mm   conjugate {err[True]:.2f} mm")
    if min(err.values()) > 0.5:
        print("  WARNING: large error for both signs - check this scene")
    return err[True] < err[False]


def convert(scene, frame):
    import h5py
    url = BASE_URL.format(s=scene)
    out = ROOT / "data" / "bcom" / scene
    print(f"[{scene}] reading the zip's table of contents ...")
    entries = list_zip(url)
    name = f"{scene}-1920x1080/data/frame_{frame}.mat"
    if name not in entries:
        raise SystemExit(f"frame not found: {name}")
    print(f"[{scene}] downloading {name} ({entries[name][1] / 1e6:.0f} MB) ...")
    raw = get_file(url, entries[name])
    with h5py.File(io.BytesIO(raw), "r") as f:
        holo = mat_var(f, "hologram")                    # (1080, 1920, 3) complex
        depth = mat_var(f, "depthMap").astype(np.float32)  # (1080, 1920) uint8 -> float
        amp = mat_var(f, "amplitude").astype(np.float32)
        dmins, dmaxs = np.ravel(f["depthMin"][()]), np.ravel(f["depthMax"][()])
        pitch = float(np.ravel(f["pixelPitch"][()])[0])
        lams = np.ravel(f["wavelength"][()]).astype(float)
    c = int(np.argmin(np.abs(lams - 532e-9)))         # green channel
    lam = float(lams[c])
    # each colour can have its own hologram, depth map and depth range: keep the green one
    if holo.ndim == 3: holo = holo[..., c]
    if depth.ndim == 3: depth = depth[..., c]
    if amp.ndim == 3: amp = amp[..., c]
    dmin = float(dmins[c] if len(dmins) == len(lams) else dmins[0])
    dmax = float(dmaxs[c] if len(dmaxs) == len(lams) else dmaxs[0])
    print(f"  green channel: hologram {holo.shape}, depth {depth.shape}, depth range {dmin*100:.3f}-{dmax*100:.3f} cm")
    if holo.shape != depth.shape:
        raise SystemExit(f"hologram {holo.shape} and depth map {depth.shape} have different sizes")
    r0, c0 = (holo.shape[0] - CROP) // 2, (holo.shape[1] - CROP) // 2
    sl = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
    holo, depth, amp = holo[sl], depth[sl], amp[sl]
    depth_mm = (depth / 255.0 * (dmax - dmin) + dmin) * 1000.0   # formula from the dataset's readme
    if check_sign(holo, depth_mm, (depth > 0) & (amp > 2), pitch, lam):
        holo = np.conj(holo)

    # Pixels where the scene sends no light (black in the scene's amplitude image) have no depth that
    # focus can measure: the empty space around the scene (stored as depth 0) and black textures
    # (e.g. the black squares of the chessboard). Like the rook's background, they are set to NaN
    # and left out of the error.
    background = amp <= 2   # amplitude image is 0..255; <= 2 means (almost) no light
    depth_mm[background] = np.nan
    print(f"  no-light pixels (background) set to NaN: {100 * background.mean():.0f}% of the pixels")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "hologram.npy", holo.astype(np.complex64))
    np.save(out / "depth_mm.npy", depth_mm.astype(np.float32))
    # Like the paper (Sec. 4): the same reconstruction interval for every scene, 0.0049 cm to 1.23 cm,
    # sampled with N = 250 planes. So one plane has the same size as in the paper's tables.
    z_paper = [0.0049e-2, 1.23e-2]
    json.dump(dict(scene=f"b<>com {scene}, frame {frame}, green 532 nm, centre crop {CROP}x{CROP}, "
                         f"scene depth {dmin*1000:.2f}-{dmax*1000:.2f} mm",
        hologram_file="hologram.npy", hologram_dtype="complex64", hologram_shape=[CROP, CROP],
        hologram_kind="complex object wave", wavelength_m=lam, pitch_m=pitch, hologram_width_m=CROP * pitch,
        object_centre_distance_m=(dmin + dmax) / 2, object_depth_range_m=z_paper, object_width_m=CROP * pitch,
        depth_file="depth_mm.npy", depth_dtype="float32", depth_shape=[CROP, CROP], depth_units="mm",
        array_convention="row-major", pixel_position_m="centre", propagation_sign="+z"),
        open(out / "metadata.json", "w"), indent=2)
    print(f"[{scene}] saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    ap.add_argument("--frame", type=int, default=1, help="frame number, 1 to 300")
    args = ap.parse_args()
    for s in args.scenes:
        convert(s, args.frame)
