# Automatic Depth Map Retrieval from Digital Holograms Using a Depth-from-Focus Approach

Reproduction project for the **Computer Vision** course, implementing the Depth-from-Focus (DFF) pipeline for computer-generated holograms (CGHs) with Angular Spectrum Method (ASM) reconstruction, Auto-Switch optimal plane selection, and Voting Agreement.

---

## Paper Citation

> N. Madali, A. Gilles, P. Gioia, and L. Morin, *"Automatic depth map retrieval from digital holograms using a depth-from-focus approach,"* **Applied Optics**, Vol. 62, No. 10, pp. D77–D89, April 2023.  
> DOI: [https://doi.org/10.1364/AO.478634](https://doi.org/10.1364/AO.478634)

A copy of the original paper is included in the project root as `paper.pdf`.

---

## Team

* **Vlad Lazar**
* **Kawtar Bidoukhach**
* **Khadija Gaizi**

---

## Repository Structure

```text
Depth_map_retrieval_DFF/
├── code/
│   ├── asm_propagator.py     # Band-limited Angular Spectrum Method (ASM) propagation
│   ├── evaluate.py           # Tests: reconstruction (Part 1), focus + auto-switch (Part 2), voting (Part 3)
│   ├── focus.py              # 6 focus operators (GLVA, GLVN, CONT, GRAT, LAPD, DCTE) & Auto-Switch selection
│   ├── main.py               # Main entry point (choose the mode and the dataset)
│   ├── utils.py              # Paths, PaddedVolume, L1 metric, seeds, data I/O, downsampling
│   ├── voting.py             # Voting Agreement, all-in-focus image and 3D point cloud
│   ├── analysis.py           # Part 4: comparison with the paper, figures and key numbers (results/analysis/)
│   ├── extensions.py         # Extensions beyond the paper (results/extensions/)
│   ├── extensions_report.py  # Tables and figures of the extensions
│   └── viewer.py             # Interactive viewer: depth maps, error maps and per-pixel focus curves
├── data/
│   ├── README-data.txt       # How to get the two datasets
│   ├── rook_hologram_data/   # Teacher's rook hologram (not in the repository, see README-data.txt)
│   └── bcom/
│       └── download_bcom.py  # Downloads the paper's 5 scenes from b<>com (cars, dices, piano, table, woods)
├── results/
│   ├── rook/                 # Results on the rook: metrics.csv, tables/, tests/, figures/
│   ├── bcom/                 # Results on b<>com: one folder per scene + metrics.csv and tables/ (average of the 5 scenes)
│   ├── analysis/             # Comparison with the paper: figures + summary.md
│   └── extensions/           # Extensions: extensions.csv, summary.md, figures
├── algorithm.txt             # Pseudocode of the DFF algorithm
├── paper.pdf                 # Original research paper
├── report.pdf                # Final project report
├── requirements.txt          # Python package dependencies
├── run.sh                    # Single-command execution wrapper script
└── README.md                 # Project documentation
```

Big files are not in the repository (see `.gitignore`): the datasets and the reconstructed focal stacks (`results/**/full_run/`, about 1 GB each). `run.sh` creates them again.

---

## Datasets

We use two datasets. Both are brought to `1024 x 1024` pixels, like the holograms of the paper.

1. **Rook (teacher's dataset):** one computer-generated hologram of a chess rook (`4096 x 4096`, `complex64`, $\lambda = 520\text{ nm}$, pixel pitch $= 3.72\ \mu\text{m}$, depth range $[0.11496, 0.12406]\text{ m}$) with its ground-truth depth map. The reconstructions are downsampled by 4 (average of 4x4 pixels) to get `1024 x 1024`.
2. **b<>com (the paper's scenes):** the paper uses the scenes cars, dices, piano, table and woods from the public b<>com holographic dataset. We take frame 1 of each scene, the green channel ($\lambda = 532\text{ nm}$, pixel pitch $= 6.4\ \mu\text{m}$) and a centre crop of `1024 x 1024` (no downsampling). They are not exactly the paper's holograms, but they are the closest public data.

See `data/README-data.txt` for how to get them.

---

## Environment & Requirements

* **Python:** 3.10 – 3.12 (64-bit)
* **Dependencies:** Listed in `requirements.txt` (`torch`, `numpy`, `opencv-python`, `matplotlib`, `h5py`)
* **Reproducibility:** Random seeds for Python, NumPy, and PyTorch are fixed to `42` via `set_seed(42)` in `code/utils.py`.
* **Paths:** All paths are strictly relative to the project root (no hardcoded absolute paths).

---

## How to Run

The wrapper script `run.sh` automatically creates a local virtual environment (`.venv`), installs the required packages from `requirements.txt` (with CUDA support if an NVIDIA GPU is detected), and executes the code without requiring any manual edits.

Choose the dataset with `--data rook` (default) or `--data bcom`.

### 0. Get the data
```bash
bash run.sh download_bcom
```
Downloads frame 1 of the 5 b<>com scenes (about 47 MB each) into `data/bcom/`. The rook data must be put in `data/rook_hologram_data/` (see `data/README-data.txt`).

### 1. Reproduce our results (Parts 1 + 2 + 3, like Tables 2 and 3 of the paper)
```bash
bash run.sh test_voting --data bcom
bash run.sh test_voting --data rook
```
For each scene: ASM reconstruction of $N = 250$ planes, focus measures (6 operators x 5 patch sizes: 5, 9, 13, 17, 21), argmax and Auto-Switch, with and without Voting Agreement, and the error of the paper (Eq. 7). For b<>com, the 5 scenes are then averaged like in the paper.

Outputs: `results/<dataset>/metrics.csv`, `results/<dataset>/tables/` (paper-style tables: `table2_no_voting.csv`, `table3_voting.csv`, values written as argmax / auto-switch), figures in `results/<dataset>/tests/test_voting/` and `results/<dataset>/figures/`.

### 2. Run the Full DFF Pipeline
```bash
bash run.sh
```
Runs the complete pipeline on one configuration: ASM reconstruction, focus measure with Auto-Switch, Voting Agreement, all-in-focus image, 3D point cloud and metrics.

### 3. Run the ASM Reconstruction Test (Part 1 Verification)
```bash
bash run.sh test_reconstruction
```
This propagates the hologram across all 250 planes and outputs:
* An annotated MP4 video (`results/rook/tests/test_reconstruction/reconstruction_volume.mp4`) showing focus progression across $z$.
* PNG amplitude snapshots and corresponding ground-truth in-focus masks every 25 frames.

### 4. Run the Focus Operator & Auto-Switch Test (Part 2 only, no voting)
```bash
bash run.sh test_focus --data rook
```
Compares classical **Argmax** vs. **Auto-Switch** for every operator and patch size, and saves figures in `results/<dataset>/tests/test_focus/`.

### 5. Compare with the paper (Part 4 analysis)
```bash
bash run.sh analysis
```
Reads `results/rook/metrics.csv` and `results/bcom/**/metrics.csv` (no dataset, no GPU, a few seconds) and writes to `results/analysis/`:
* `reproduction_vs_paper.png`: our b<>com Tables 2 and 3 against the paper's, one point per table cell
* `l1_vs_patch_size.png`, `gains_13x13.png`, `per_scene_13x13.png`, `metric_effect.png`, `runtime_13x13.png`
* `summary.md`: agreement with the paper, gains of Auto-Switch and voting, best configurations

**Eq. 7 has two possible normalisations.** As printed, it divides the summed error by all `Nx x Ny` pixels, so the background counts as zero error. The paper's numbers match this version (`l1_planes_eq7`, used in `tables/`). The mean error of an object pixel (`l1_planes`, `tables/objects_only/`) is about 7x larger on both datasets, because only ~14% of each image is counted.

### 6. Extensions beyond the paper
```bash
bash run.sh download_bcom     # once
bash run.sh extensions
```
On the 5 b<>com scenes, 13x13 patch, GLVN / DCTE / LAPD / CONT: confidence-weighted voting (suggested in the paper's discussion), a per-pixel confidence map, sub-plane depth (parabola fit), denoising before the focus measure, operator fusion, fewer planes and coarse-to-fine search. About 1.5 h on a 2-core CPU, faster on a GPU. Outputs in `results/extensions/` (`summary.md`, `extensions.csv`, figures).

### 7. Interactive viewer
```bash
bash run.sh viewer --data bcom/dices      # or --data rook, bcom/cars, ...
```
Needs the focal stack written by `test_voting`. Choose an operator, a patch size, argmax or Auto-Switch and voting, then press *Compute depth map* to see the estimate and its error map with the L1 error and the paper's value. Click any pixel to see its focus curve over the 250 planes, with the mean (speckle level), the planes chosen by argmax, Auto-Switch and voting, and the true depth. A slider scrolls through the reconstructions and highlights the pixels in focus.

---

## Hardware & Runtime

* **Part 1 (ASM Reconstruction, 250 planes @ `4096 x 4096`):** `214.2 seconds` on an `NVIDIA RTX 3050 Laptop GPU (6 GB VRAM)`, peak allocated VRAM `1.20 GB`.
* **`bash run.sh test_voting --data bcom`** (5 scenes, 6 operators, 5 patch sizes): about **6.5 hours** on our laptop.
* **`bash run.sh test_voting --data rook`**: about **1.5 – 2 hours** on our laptop.

The focal stacks are saved in `results/**/full_run/`, so a second run is faster.

---

## Expected Results (for quick verification)

L1 error in planes, 13x13 patch, Auto-Switch + voting. Eq. 7 = the paper's metric (divided by all pixels); "object" = mean error of an object pixel.

| Dataset | Operator | Eq. 7 (ours) | Eq. 7 (paper, Table 3) | Object pixels (ours) |
| --- | --- | --- | --- | --- |
| b<>com, mean of 5 scenes | GLVA | 1.92 | 1.91 | 17.12 |
| b<>com, mean of 5 scenes | CONT | 1.60 | 1.54 | 16.06 |
| b<>com, mean of 5 scenes | GLVN | 1.22 | 2.99 | 10.29 |
| b<>com, mean of 5 scenes | DCTE | 0.34 | 8.84 | 3.34 |
| Rook | GLVN | 0.35 | - | 2.40 |
| Rook (best: GLVN, 17x17) | GLVN | 0.34 | - | 2.32 (0.084 mm) |

Full tables: `results/<dataset>/tables/`; comparison with the paper: `results/analysis/summary.md`.

---

## Changes from the original code

- **focus.py:** added GRAT, LAPD and DCTE (6 operators, like the paper). CONT, GRAT, LAPD and DCTE are computed on each patch (Eq. 5); the old whole-image versions are kept as `*_img`. GLVA now returns the standard deviation (like Pertuz's `fmeasure.m`). Each focus measure is computed once for both argmax and auto-switch (same results, faster).
- **evaluate.py:** runs all 6 operators and 5 patch sizes (5 to 21). Added the paper's plane formula (Eq. 3), gray-scale conversion (0-255), foreground mask and error metric (Eq. 7), and saves paper-style tables.
- **voting.py (new):** Voting Agreement, all-in-focus image and 3D point cloud (Part 3).
- **main.py:** new `test_voting` mode, `--data rook` / `--data bcom` option (the 5 b<>com scenes are averaged), results saved in `results/rook/` and `results/bcom/`.
- **utils.py:** added downsampling by 4 for the rook (`4096 x 4096 -> 1024 x 1024`).
- **data/bcom/download_bcom.py (new):** downloads the b<>com dataset (`bash run.sh download_bcom`).
- **run.sh / requirements.txt:** new modes `test_voting` and `download_bcom`; added `h5py`.
