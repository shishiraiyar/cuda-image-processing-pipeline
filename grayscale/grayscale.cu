#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstdio>

const float grayFracR = 0.21;
const float grayFracG = 0.71;
const float grayFracB = 1 - grayFracR - grayFracG;

__global__ void rgbToGrayscale(unsigned char *input, unsigned char *output, int w, int h) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int inputRow = 3 * row;
    int inputCol = 3 * col;

    unsigned char r = input[inputRow * w + inputCol];
    unsigned char g = input[inputRow * w + inputCol + 1];
    unsigned char b = input[inputRow * w + inputCol + 2];

    unsigned char gray = (unsigned char) (grayFracR * r + grayFracG * g + grayFracB * b);

    output[row * w + col] = gray;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Usage: %s <input.bmp> [output.bmp]\n", argv[0]);
        return 1;
    }

    const char *inPath  = argv[1];
    const char *outPath = (argc >= 3) ? argv[2] : "output.bmp";

    int w, h, ch;
    unsigned char *h_img = stbi_load(inPath, &w, &h, &ch, 3);  // force 3 channels
    if (!h_img) {
        printf("load failed: %s\n", inPath);
        return 1;
    }
    printf("Loaded %s: %dx%d, original channels=%d (buffer=3)\n", inPath, w, h, ch);

    unsigned char *d_img, *d_gray;

    size_t inputSize = h * w * 3 * sizeof(unsigned char);
    size_t outputSize = h * w * sizeof(unsigned char);
    cudaMalloc(&d_img, inputSize);
    cudaMalloc(&d_gray, outputSize);

    cudaMemcpy(d_img, h_img, inputSize, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(32, 32);
    int blocksX =  (w + threadsPerBlock.x - 1) /threadsPerBlock.x;
    int blocksY = (h + threadsPerBlock.y - 1) / threadsPerBlock.y;
    dim3 blocks(blocksX, blocksY);

    rgbToGrayscale<<<blocks, threadsPerBlock>>>(d_img, d_gray, w, h);

    cudaDeviceSynchronize();

    unsigned char *h_gray = (unsigned char *)malloc(outputSize);
    cudaMemcpy(h_gray, d_gray, outputSize, cudaMemcpyDeviceToHost);

    stbi_write_bmp(outPath, w, h, 1, h_gray);
    printf("Wrote %s\n", outPath);

    free(h_img);
    free(h_gray);

    cudaFree(d_img);
    cudaFree(d_gray);

    return 0;
}