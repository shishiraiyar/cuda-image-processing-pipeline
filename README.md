# CUDA image processing

Processes images with GPU grayscale conversion, Gaussian blur, Laplacian edge
detection, and a red edge overlay. The threshold is a fixed constant of `32` in
`threshold.cu`.

Build with an installed CUDA toolchain (and a supported host compiler):

```powershell
nvcc -std=c++17 main.cu pipeline.cu grayscale.cu gaussianBlur.cu edgeDetection.cu threshold.cu -o pipeline.exe
```

Run with an input folder and an output folder:

```powershell
.\pipeline.exe .\images .\processed
```

BMP files are processed sequentially in sorted path order, without searching
subfolders. Mixed resolutions and case-insensitive `.bmp` extensions are supported.
Both folder paths are required. The output directory is created if needed.
For example, `photo.bmp` produces `photo_overlay.bmp` and `photo_mask.bmp`.

Invalid images are reported and skipped; the final exit status is nonzero if any
were skipped. CUDA, filesystem, and output-write failures stop the run.
Empty BMP folders are an error.

Existing outputs are overwritten automatically; no flag or output-path preflight
is used. Use a separate output folder to avoid replacing input files.
CUDA streams and overlapping image processing are not implemented yet.
