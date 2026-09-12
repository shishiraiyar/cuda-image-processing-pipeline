#include "kernels.cuh"
#include <cmath>

__global__ void edgeDetection(unsigned char *input, unsigned char *output, int w, int h) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= h || col >= w) return;

    const float kernel[3][3] = {{0, -1, 0}, 
                                {-1, 4, -1}, 
                                {0, -1, 0}};
    float val = 0;
    for (int i = 0; i < 3; i++) {
        int inputRow = row - 1 + i;
        if (inputRow < 0) inputRow = 0;
        if (inputRow >= h) inputRow = h - 1;

        for (int j = 0; j < 3; j++)  {
            int inputCol = col - 1 + j;
            if (inputCol < 0) inputCol = 0;
            if (inputCol >= w) inputCol = w - 1;

            val += (float)(input[inputRow * w + inputCol]) * kernel[i][j];
        }
    }
    val = fabsf(val);
    if (val > 255) val = 255;
    output[row * w + col] = (unsigned char) val;
}