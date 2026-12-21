DATA - how to get the two datasets
==================================

The datasets are not in the GitHub repository (too big). After getting them, data/ looks like this:

data/
  rook_hologram_data/
    rook_hologram.npy      complex hologram, 4096 x 4096, complex64
    rook_depth_mm.npy      ground-truth depth map in mm, 4096 x 4096, float32 (NaN = no object)
    metadata.json          wavelength, pixel pitch, depth range, ...
  bcom/
    download_bcom.py       download script (in the repository)
    cars/  dices/  piano/  table/  woods/
      hologram.npy         complex hologram, 1024 x 1024, complex64
      depth_mm.npy         ground-truth depth map in mm, 1024 x 1024, float32 (NaN = background)
      metadata.json


1) Rook dataset (teacher's dataset)
-----------------------------------
Computer-generated hologram of a chess rook, given by the teacher with the project.
- 4096 x 4096 pixels, wavelength 520 nm, pixel pitch 3.72 um
- object depth range 0.11496 - 0.12406 m (about 12 cm from the hologram)
Put the 3 files above in data/rook_hologram_data/. Nothing else to do.
The code downsamples the reconstructions by 4 (4096 -> 1024 pixels), like the size used in the paper.


2) b<>com dataset (the paper's scenes)
--------------------------------------
The paper uses the scenes cars, dices, piano, table and woods from the b<>com holographic dataset.
They are public (research use only):
    https://hologram-repository.labs.b-com.com/#/holographic-videos
Citation: A. Gilles, P. Gioia, N. Madali, A. E. Rhammad, L. Morin, "Open access dataset of holographic
videos for codec analysis and machine learning applications", QoMEX 2023.

Download (from the project root):
    bash run.sh download_bcom

Each scene is a video in a 13 GB zip file, so the script does not download the whole zip.
It reads only the files of one frame (about 47 MB per scene) with HTTP range requests.
Then it converts them to our format:
- frame 1 of each scene (the paper also uses single frames)
- green channel only: wavelength 532 nm, pixel pitch 6.4 um
- centre crop of 1024 x 1024 pixels (the holograms are 1920 x 1080)
- depth map converted to mm with the min / max depth given in the b<>com files
- pixels with (almost) no light (background, black textures) are set to NaN, so they are not counted
  in the error
- the propagation direction is checked with a quick depth-from-focus test; if the hologram is saved
  with the other sign, it is conjugated (this was the case for the table scene)
- same reconstruction range for all scenes, like the paper: 0.0049 - 1.23 cm

Options:
    bash run.sh download_bcom --scenes dices     only one scene
    bash run.sh download_bcom --frame 150        another frame of the video

Running the download again overwrites the files with the same data.
