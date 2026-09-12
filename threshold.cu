#include "kernels.cuh"

__global__ void thresholdAndOverlay(const unsigned char *original, const unsigned char *edges,
                                    unsigned char *mask, unsigned char *overlay,
                                    int w, int h) {
    const int threshold = 32;

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= h || col >= w) return;

    int pixel = row * w + col;
    bool isEdge = edges[pixel] > threshold;

    mask[pixel] = isEdge ? 255 : 0;
    overlay[pixel * 3] = isEdge ? 255 : original[pixel * 3];
    overlay[pixel * 3 + 1] = isEdge ? 0 : original[pixel * 3 + 1];
    overlay[pixel * 3 + 2] = isEdge ? 0 : original[pixel * 3 + 2];
}
