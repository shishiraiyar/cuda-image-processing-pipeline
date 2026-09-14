# Design overview

## Pipeline design

The program reads BMP images from an input folder and saves two results for each
image: a binary edge mask and the original image with its edges marked in red.

```text
Load BMP (CPU)
  -> Upload
  -> Grayscale -> Gaussian blur -> Laplacian edges -> Threshold + overlay (GPU)
  -> Download
  -> Save mask and overlay (CPU)
```

A 3x3 Gaussian filter smooths the image before edge detection. Edge values above
32 become white in the mask. At image borders, filters use the nearest valid
pixel. Images can have different dimensions, up to 8192 x 8192.

Each of the four reusable image slots has its own **CUDA stream**, an ordered
queue of GPU work. An image's upload, kernels and downloads use the same stream
so they run in the right order. Separate streams allow work from different
images to overlap when GPU resources are available.

After queuing an image's work, the CPU can load the next image. A CUDA completion
event marks when both output downloads are finished. The CPU waits for that
event before saving a slot's outputs or reusing its buffers. Remaining images
are finished at the end.

## GPU and memory efficiency

A header scan finds the largest image so all GPU and pinned CPU buffers can be
allocated once. Pinned memory allows transfers to be queued asynchronously.

The original RGB image is uploaded once. Grayscale, blur and edge results stay
on the GPU; only the final mask and overlay are downloaded. Thresholding and
overlay generation share one kernel pass. Memory use depends on the largest
image and slot count, not the number of files in the folder.

## Performance results

These measurements came from a Linux machine with an NVIDIA RTX A1000 (8 GB),
CUDA 13.4 and driver 580.159.04. Nsight Systems 2026.3.2 recorded the GPU activity.
The same build, without extra host optimization flags, was used for every batch.

Each batch contained ten stapler images. Larger images were resized using
nearest-neighbor sampling. The mixed batch included one 2048 x 2048 image and nine
random sizes within 768-3072 pixels per dimension, with seed 20260913.

Mean GPU kernel durations in milliseconds:

| Images | Grayscale | Gaussian blur | Edge detection | Threshold + overlay |
| --- | ---: | ---: | ---: | ---: |
| 500 x 500 | 0.016 | 0.019 | 0.018 | 0.020 |
| 2048 x 2048 | 0.222 | 0.311 | 0.310 | 0.333 |
| Mixed sizes | 0.201 | 0.273 | 0.273 | 0.321 |

All batches produced the expected outputs. In these captures, each image's GPU
work finished before the CPU submitted the next image, so no cross-image GPU
overlap was observed. The table measures kernels, not GPU utilization or total
image-processing time.

## Modularity and scalability

The processing stages are separate, so filters can be added or replaced without
changing the folder-processing interface. The slot count can also be increased
to allow more images in flight, at the cost of more memory. Whether that helps
depends on the GPU and how quickly the CPU supplies images.
