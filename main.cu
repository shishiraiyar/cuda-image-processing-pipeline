#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstdio>

#include "gaussianBlur.cu"
#include "grayscale.cu"
#include "edgeDetection.cu"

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

    unsigned char *d_blur;
    cudaMalloc(&d_blur, outputSize);

    gaussianBlur<<<blocks, threadsPerBlock>>>(d_gray, d_blur, w, h);

    unsigned char *d_edge;
    cudaMalloc(&d_edge, outputSize);

    edgeDetection<<<blocks, threadsPerBlock>>>(d_blur, d_edge, w, h);

    unsigned char *h_edge = (unsigned char *)malloc(outputSize);
    cudaMemcpy(h_edge, d_edge, outputSize, cudaMemcpyDeviceToHost);

    stbi_write_bmp(outPath, w, h, 1, h_edge);
    printf("Wrote %s\n", outPath);

    stbi_image_free(h_img);
    free(h_edge);

    cudaFree(d_img);
    cudaFree(d_gray);
    cudaFree(d_blur);
    cudaFree(d_edge);

    return 0;
}