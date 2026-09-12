#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "kernels.cuh"

namespace {

bool checkCuda(cudaError_t error, const char *operation) {
    if (error == cudaSuccess) return true;

    const char *message = cudaGetErrorString(error);
    fprintf(stderr, "%s failed: CUDA error %d (%s)\n", operation,
            static_cast<int>(error), message ? message : "description unavailable");
    return false;
}

struct DeviceBuffer {

    unsigned char *data = nullptr;

    ~DeviceBuffer() {
        if (data) {
            checkCuda(cudaFree(data), "cudaFree");
        }
    }
};

}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Usage: %s <input.bmp> [output.bmp]\n", argv[0]);
        return 1;
    }

    const char *inPath  = argv[1];
    const char *outPath = (argc >= 3) ? argv[2] : "output.bmp";

    int w, h, ch;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> h_img(
        stbi_load(inPath, &w, &h, &ch, 3), stbi_image_free);  // force 3 channels
    if (!h_img) {
        fprintf(stderr, "load failed: %s (%s)\n", inPath, stbi_failure_reason());
        return 1;
    }
    printf("Loaded %s: %dx%d, original channels=%d (buffer=3)\n", inPath, w, h, ch);

    size_t inputSize = h * w * 3 * sizeof(unsigned char);
    size_t outputSize = h * w * sizeof(unsigned char);

    DeviceBuffer d_img, d_gray;
    if (!checkCuda(cudaMalloc(&d_img.data, inputSize), "cudaMalloc(d_img)") ||
        !checkCuda(cudaMalloc(&d_gray.data, outputSize), "cudaMalloc(d_gray)")) {
        return 1;
    }

    if (!checkCuda(cudaMemcpy(d_img.data, h_img.get(), inputSize, cudaMemcpyHostToDevice),
                   "cudaMemcpy(host to device)")) {
        return 1;
    }

    dim3 threadsPerBlock(32, 32);
    int blocksX =  (w + threadsPerBlock.x - 1) /threadsPerBlock.x;
    int blocksY = (h + threadsPerBlock.y - 1) / threadsPerBlock.y;
    dim3 blocks(blocksX, blocksY);

    rgbToGrayscale<<<blocks, threadsPerBlock>>>(d_img.data, d_gray.data, w, h);
    if (!checkCuda(cudaGetLastError(), "rgbToGrayscale launch") ||
        !checkCuda(cudaDeviceSynchronize(), "rgbToGrayscale execution")) {
        return 1;
    }

    DeviceBuffer d_blur;
    if (!checkCuda(cudaMalloc(&d_blur.data, outputSize), "cudaMalloc(d_blur)")) {
        return 1;
    }

    gaussianBlur<<<blocks, threadsPerBlock>>>(d_gray.data, d_blur.data, w, h);
    if (!checkCuda(cudaGetLastError(), "gaussianBlur launch")) {
        return 1;
    }

    DeviceBuffer d_edge;
    if (!checkCuda(cudaMalloc(&d_edge.data, outputSize), "cudaMalloc(d_edge)")) {
        return 1;
    }

    edgeDetection<<<blocks, threadsPerBlock>>>(d_blur.data, d_edge.data, w, h);
    if (!checkCuda(cudaGetLastError(), "edgeDetection launch")) {
        return 1;
    }

    std::unique_ptr<unsigned char, decltype(&std::free)> h_edge(
        static_cast<unsigned char *>(std::malloc(outputSize)), std::free);
    if (!h_edge) {
        fprintf(stderr, "failed to allocate %zu bytes for the output image\n", outputSize);
        return 1;
    }

    if (!checkCuda(cudaMemcpy(h_edge.get(), d_edge.data, outputSize, cudaMemcpyDeviceToHost),
                   "cudaMemcpy(device to host)")) {
        return 1;
    }

    if (!stbi_write_bmp(outPath, w, h, 1, h_edge.get())) {
        fprintf(stderr, "write failed: %s\n", outPath);
        return 1;
    }
    printf("Wrote %s\n", outPath);

    return 0;
}