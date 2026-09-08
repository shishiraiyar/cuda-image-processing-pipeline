#include "stb_image.h"
#include "stb_image_write.h"
#include <cstdio>

__global__ void gaussianBlur(unsigned char *input, unsigned char *output, int w, int h) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= h || col >= w) return;

    if (row == 0 || row == h - 1 || col == 0 || col == w - 1) {
        output[row * w + col] = input[row * w + col];
    }
    const float kernel[3][3] = {{0.0625, 0.125, 0.0625}, 
                                {0.125, 0.25, 0.125}, 
                                {0.0625, 0.125, 0.0625}};
    float val = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++)  {
            val += (float)(input[(row - 1 + i) * w + (col - 1 + j)]) * kernel[i][j];
        }
    }
    if (val > 255) val = 255;
    output[row * w + col] = (unsigned char) val;
}