#include "kernels.cuh"

constexpr float grayFracR = 0.21;
constexpr float grayFracG = 0.71;
constexpr float grayFracB = 1 - grayFracR - grayFracG;

__global__ void rgbToGrayscale(unsigned char *input, unsigned char *output, int w, int h) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= h || col >= w) return;

    unsigned char r = input[(row * w + col) * 3];
    unsigned char g = input[(row * w + col) * 3 + 1];
    unsigned char b = input[(row * w + col) * 3 + 2];

    unsigned char gray = (unsigned char) (grayFracR * r + grayFracG * g + grayFracB * b);

    output[row * w + col] = gray;
}