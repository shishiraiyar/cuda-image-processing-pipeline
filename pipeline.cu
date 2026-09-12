#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "kernels.cuh"
#include "pipeline.cuh"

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

ImageResult processImage(const std::string &inPath, const std::string &outPath,
                         const std::string &maskPath) {
    int w, h, ch;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> h_img(
        stbi_load(inPath.c_str(), &w, &h, &ch, 3), stbi_image_free);  // force 3 channels
    if (!h_img) {
        fprintf(stderr, "load failed: %s (%s)\n", inPath.c_str(), stbi_failure_reason());
        return InvalidImage;
    }
    printf("Loaded %s: %dx%d, original channels=%d (buffer=3)\n", inPath.c_str(), w, h, ch);

    size_t inputSize = h * w * 3 * sizeof(unsigned char);
    size_t outputSize = h * w * sizeof(unsigned char);

    DeviceBuffer d_img, d_gray;
    if (!checkCuda(cudaMalloc(&d_img.data, inputSize), "cudaMalloc(d_img)") ||
        !checkCuda(cudaMalloc(&d_gray.data, outputSize), "cudaMalloc(d_gray)")) {
        return ProcessingFailed;
    }

    if (!checkCuda(cudaMemcpy(d_img.data, h_img.get(), inputSize, cudaMemcpyHostToDevice),
                   "cudaMemcpy(host to device)")) {
        return ProcessingFailed;
    }

    dim3 threadsPerBlock(32, 32);
    int blocksX =  (w + threadsPerBlock.x - 1) /threadsPerBlock.x;
    int blocksY = (h + threadsPerBlock.y - 1) / threadsPerBlock.y;
    dim3 blocks(blocksX, blocksY);

    rgbToGrayscale<<<blocks, threadsPerBlock>>>(d_img.data, d_gray.data, w, h);
    if (!checkCuda(cudaGetLastError(), "rgbToGrayscale launch") ||
        !checkCuda(cudaDeviceSynchronize(), "rgbToGrayscale execution")) {
        return ProcessingFailed;
    }

    DeviceBuffer d_blur;
    if (!checkCuda(cudaMalloc(&d_blur.data, outputSize), "cudaMalloc(d_blur)")) {
        return ProcessingFailed;
    }

    gaussianBlur<<<blocks, threadsPerBlock>>>(d_gray.data, d_blur.data, w, h);
    if (!checkCuda(cudaGetLastError(), "gaussianBlur launch")) {
        return ProcessingFailed;
    }

    DeviceBuffer d_edge;
    if (!checkCuda(cudaMalloc(&d_edge.data, outputSize), "cudaMalloc(d_edge)")) {
        return ProcessingFailed;
    }

    edgeDetection<<<blocks, threadsPerBlock>>>(d_blur.data, d_edge.data, w, h);
    if (!checkCuda(cudaGetLastError(), "edgeDetection launch")) {
        return ProcessingFailed;
    }

    DeviceBuffer d_mask, d_overlay;
    if (!checkCuda(cudaMalloc(&d_mask.data, outputSize), "cudaMalloc(d_mask)") ||
        !checkCuda(cudaMalloc(&d_overlay.data, inputSize), "cudaMalloc(d_overlay)")) {
        return ProcessingFailed;
    }

    thresholdAndOverlay<<<blocks, threadsPerBlock>>>(d_img.data, d_edge.data,
                                                    d_mask.data, d_overlay.data,
                                                    w, h);
    if (!checkCuda(cudaGetLastError(), "thresholdAndOverlay launch")) {
        return ProcessingFailed;
    }

    std::unique_ptr<unsigned char, decltype(&std::free)> h_mask(
        static_cast<unsigned char *>(std::malloc(outputSize)), std::free);
    if (!h_mask) {
        fprintf(stderr, "failed to allocate %zu bytes for the mask\n", outputSize);
        return ProcessingFailed;
    }

    std::unique_ptr<unsigned char, decltype(&std::free)> h_overlay(
        static_cast<unsigned char *>(std::malloc(inputSize)), std::free);
    if (!h_overlay) {
        fprintf(stderr, "failed to allocate %zu bytes for the overlay\n", inputSize);
        return ProcessingFailed;
    }

    if (!checkCuda(cudaMemcpy(h_mask.get(), d_mask.data, outputSize, cudaMemcpyDeviceToHost),
                   "cudaMemcpy(mask to host)") ||
        !checkCuda(cudaMemcpy(h_overlay.get(), d_overlay.data, inputSize, cudaMemcpyDeviceToHost),
                   "cudaMemcpy(overlay to host)")) {
        return ProcessingFailed;
    }

    if (!stbi_write_bmp(outPath.c_str(), w, h, 3, h_overlay.get())) {
        fprintf(stderr, "write failed: %s\n", outPath.c_str());
        return ProcessingFailed;
    }
    printf("Wrote %s\n", outPath.c_str());

    if (!stbi_write_bmp(maskPath.c_str(), w, h, 1, h_mask.get())) {
        fprintf(stderr, "write failed: %s\n", maskPath.c_str());
        return ProcessingFailed;
    }
    printf("Wrote %s\n", maskPath.c_str());

    return ImageProcessed;
}