# CUDA image processing

Processes images with GPU grayscale conversion, Gaussian blur, Laplacian edge
detection, and a red edge overlay. The threshold is a fixed constant of `32` in
`threshold.cu`.

Build with an installed CUDA toolchain (and a supported host compiler):

```powershell
nvcc -std=c++17 main.cu pipeline.cu grayscale.cu gaussianBlur.cu edgeDetection.cu threshold.cu -o pipeline.exe
```

Running requires a CUDA-capable NVIDIA GPU and a compatible driver.

Run with an input folder and an output folder:

```powershell
.\pipeline.exe .\images .\processed
```

BMP files are submitted in sorted path order, without searching subfolders.
Mixed resolutions and case-insensitive `.bmp` extensions are supported.
Both folder paths are required. The output directory is created if needed.
For example, `photo.bmp` produces `photo_overlay.bmp` and `photo_mask.bmp`.

Invalid images are reported and skipped; the final exit status is nonzero if any
were skipped. CUDA, filesystem, and output-write failures stop the run.
Empty BMP folders are an error.

Existing outputs are overwritten automatically; no flag or output-path preflight
is used. Keep input files unchanged during the run and use a separate output folder.
Because loading now reads ahead, outputs that overwrite input files can change
which version of an input is processed. File aliases are not checked.

## Asynchronous processing

A header-only pass finds the largest image. The application then allocates four
reusable image slots, each with pinned CPU buffers, GPU buffers, its own CUDA
stream, and a completion event. The slot count is the `slotCount` constant in
`main.cu`.

Each stream runs upload, grayscale, Gaussian blur, edge detection, threshold/overlay,
and both downloads in order. The CPU can load the next image while GPU work runs.
The application waits before saving a slot's outputs or reusing its memory, then
finishes all remaining images at the end. No CPU worker threads are used.

Each slot reserves 10 bytes of GPU memory and 7 bytes of pinned CPU memory per
pixel of the largest image. The CPU also holds one temporary decoded image at a time.
Increasing the slot count increases memory use; it does not guarantee higher
throughput. Actual overlap depends on the GPU, transfer hardware and CPU I/O.
