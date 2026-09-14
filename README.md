# CUDA image processing

Processes images with GPU grayscale conversion, Gaussian blur, Laplacian edge
detection, and a red edge overlay. The threshold is a fixed constant of `32` in
`threshold.cu`.

See the [design overview](docs/DESIGN.md) for the pipeline and measured results.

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
Mixed resolutions up to 8192 x 8192 and case-insensitive `.bmp` extensions are supported.
The limits are the `maxWidth` and `maxHeight` constants in `pipeline.cu`;
images exceeding either limit are reported and skipped.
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

## Kernel timings

Each successfully processed image prints the time in milliseconds for grayscale,
Gaussian blur, edge detection, and threshold/overlay. Reusable CUDA events measure
the four kernels in their slot's stream. Timings are read after the existing
completion wait; there are no extra waits between kernels.

Uploads, downloads, CPU loading/saving, and total batch time are not measured.
The event intervals reflect execution in the concurrent pipeline, so GPU
contention and scheduling can affect them; they are not isolated kernel benchmarks
or GPU-utilization measurements.
