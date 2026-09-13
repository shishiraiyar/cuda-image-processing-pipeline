#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "kernels.cuh"
#include "pipeline.cuh"

namespace {

const int maxWidth = 8192;
const int maxHeight = 8192;

bool checkCuda(cudaError_t error, const char *operation) {
    if (error == cudaSuccess) return true;

    const char *message = cudaGetErrorString(error);
    fprintf(stderr, "%s failed: CUDA error %d (%s)\n", operation,
            static_cast<int>(error), message ? message : "description unavailable");
    return false;
}

bool imagePixelCount(int width, int height, size_t &pixels) {
    if (width <= 0 || width > maxWidth || height <= 0 || height > maxHeight) return false;

    pixels = static_cast<size_t>(width) * height;
    return true;
}

}

DeviceBuffer::~DeviceBuffer() {
    if (data) checkCuda(cudaFree(data), "cudaFree");
}

PinnedBuffer::~PinnedBuffer() {
    if (data) checkCuda(cudaFreeHost(data), "cudaFreeHost");
}

FrameSlot::~FrameSlot() {
    // Submission may fail before the completion event is recorded.
    if (stream) checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(cleanup)");
    for (cudaEvent_t event : kernelEvents) {
        if (event) checkCuda(cudaEventDestroy(event), "cudaEventDestroy(kernel)");
    }
    if (complete) checkCuda(cudaEventDestroy(complete), "cudaEventDestroy");
    if (stream) checkCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
}

bool inspectImage(const std::string &path, size_t &pixelCount) {
    int w, h, ch;
    if (!stbi_info(path.c_str(), &w, &h, &ch)) {
        fprintf(stderr, "header read failed: %s (%s)\n", path.c_str(), stbi_failure_reason());
        return false;
    }
    // BMP headers use a negative height for top-down images.
    if (h < 0 && h >= -maxHeight) h = -h;
    if (!imagePixelCount(w, h, pixelCount)) {
        fprintf(stderr, "invalid image dimensions: %s (%dx%d; maximum %dx%d)\n",
                path.c_str(), w, h, maxWidth, maxHeight);
        return false;
    }
    return true;
}

bool initializeSlot(FrameSlot &slot, size_t maxPixels) {
    if (slot.stream || maxPixels == 0 || maxPixels > static_cast<size_t>(maxWidth) * maxHeight) {
        fprintf(stderr, "cannot initialize slot: already initialized or invalid capacity\n");
        return false;
    }
    size_t rgbSize = maxPixels * 3;
    if (!checkCuda(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags") ||
        !checkCuda(cudaEventCreateWithFlags(&slot.complete, cudaEventDisableTiming), "cudaEventCreateWithFlags") ||
        !checkCuda(cudaMalloc(&slot.d_img.data, rgbSize), "cudaMalloc(d_img)") ||
        !checkCuda(cudaMalloc(&slot.d_gray.data, maxPixels), "cudaMalloc(d_gray)") ||
        !checkCuda(cudaMalloc(&slot.d_blur.data, maxPixels), "cudaMalloc(d_blur)") ||
        !checkCuda(cudaMalloc(&slot.d_edge.data, maxPixels), "cudaMalloc(d_edge)") ||
        !checkCuda(cudaMalloc(&slot.d_mask.data, maxPixels), "cudaMalloc(d_mask)") ||
        !checkCuda(cudaMalloc(&slot.d_overlay.data, rgbSize), "cudaMalloc(d_overlay)") ||
        !checkCuda(cudaMallocHost(&slot.h_img.data, rgbSize), "cudaMallocHost(h_img)") ||
        !checkCuda(cudaMallocHost(&slot.h_mask.data, maxPixels), "cudaMallocHost(h_mask)") ||
        !checkCuda(cudaMallocHost(&slot.h_overlay.data, rgbSize), "cudaMallocHost(h_overlay)")) {
        return false;
    }
    for (cudaEvent_t &event : slot.kernelEvents) {
        if (!checkCuda(cudaEventCreate(&event), "cudaEventCreate(kernel)")) return false;
    }
    slot.capacityPixels = maxPixels;
    return true;
}

ImageResult submitImage(FrameSlot &slot, const std::string &inPath,
                        const std::string &outPath, const std::string &maskPath) {
    if (slot.pending || slot.capacityPixels == 0) {
        fprintf(stderr, "slot is not ready to submit: %s\n", inPath.c_str());
        return ProcessingFailed;
    }

    int w, h, ch;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> h_img(
        stbi_load(inPath.c_str(), &w, &h, &ch, 3), stbi_image_free);  // force 3 channels
    if (!h_img) {
        fprintf(stderr, "load failed: %s (%s)\n", inPath.c_str(), stbi_failure_reason());
        return InvalidImage;
    }
    size_t pixels;
    if (!imagePixelCount(w, h, pixels) || pixels > slot.capacityPixels) {
        fprintf(stderr, "image exceeds the preallocated slot capacity: %s (%dx%d)\n", inPath.c_str(), w, h);
        return InvalidImage;
    }
    printf("Loaded %s: %dx%d, original channels=%d (buffer=3)\n", inPath.c_str(), w, h, ch);

    slot.width = w;
    slot.height = h;
    slot.pixelCount = pixels;
    slot.inputPath = inPath;
    slot.overlayPath = outPath;
    slot.maskPath = maskPath;
    size_t inputSize = pixels * 3;
    std::memcpy(slot.h_img.data, h_img.get(), inputSize);
    h_img.reset();

    if (!checkCuda(cudaMemcpyAsync(slot.d_img.data, slot.h_img.data, inputSize,
                                  cudaMemcpyHostToDevice, slot.stream),
                   "cudaMemcpyAsync(host to device)")) {
        return ProcessingFailed;
    }

    dim3 threadsPerBlock(32, 32);
    int blocksX =  (w + threadsPerBlock.x - 1) /threadsPerBlock.x;
    int blocksY = (h + threadsPerBlock.y - 1) / threadsPerBlock.y;
    dim3 blocks(blocksX, blocksY);

    // Five boundaries measure the four kernels without including memory transfers.
    if (!checkCuda(cudaEventRecord(slot.kernelEvents[0], slot.stream), "cudaEventRecord(kernel start)")) {
        return ProcessingFailed;
    }

    rgbToGrayscale<<<blocks, threadsPerBlock, 0, slot.stream>>>(slot.d_img.data, slot.d_gray.data, w, h);
    if (!checkCuda(cudaGetLastError(), "rgbToGrayscale launch") ||
        !checkCuda(cudaEventRecord(slot.kernelEvents[1], slot.stream), "cudaEventRecord(grayscale)")) {
        return ProcessingFailed;
    }

    gaussianBlur<<<blocks, threadsPerBlock, 0, slot.stream>>>(slot.d_gray.data, slot.d_blur.data, w, h);
    if (!checkCuda(cudaGetLastError(), "gaussianBlur launch") ||
        !checkCuda(cudaEventRecord(slot.kernelEvents[2], slot.stream), "cudaEventRecord(gaussian)")) {
        return ProcessingFailed;
    }

    edgeDetection<<<blocks, threadsPerBlock, 0, slot.stream>>>(slot.d_blur.data, slot.d_edge.data, w, h);
    if (!checkCuda(cudaGetLastError(), "edgeDetection launch") ||
        !checkCuda(cudaEventRecord(slot.kernelEvents[3], slot.stream), "cudaEventRecord(edges)")) {
        return ProcessingFailed;
    }

    thresholdAndOverlay<<<blocks, threadsPerBlock, 0, slot.stream>>>(slot.d_img.data, slot.d_edge.data,
                                                                  slot.d_mask.data, slot.d_overlay.data,
                                                                  w, h);
    if (!checkCuda(cudaGetLastError(), "thresholdAndOverlay launch") ||
        !checkCuda(cudaEventRecord(slot.kernelEvents[4], slot.stream), "cudaEventRecord(threshold/overlay)")) {
        return ProcessingFailed;
    }

    if (!checkCuda(cudaMemcpyAsync(slot.h_mask.data, slot.d_mask.data, pixels,
                                  cudaMemcpyDeviceToHost, slot.stream),
                   "cudaMemcpyAsync(mask to host)") ||
        !checkCuda(cudaMemcpyAsync(slot.h_overlay.data, slot.d_overlay.data, inputSize,
                                  cudaMemcpyDeviceToHost, slot.stream),
                   "cudaMemcpyAsync(overlay to host)") ||
        !checkCuda(cudaEventRecord(slot.complete, slot.stream), "cudaEventRecord")) {
        return ProcessingFailed;
    }

    slot.pending = true;
    return ImageSubmitted;
}

bool finishImage(FrameSlot &slot) {
    if (!slot.pending) {
        fprintf(stderr, "cannot finish an empty slot\n");
        return false;
    }
    if (!checkCuda(cudaEventSynchronize(slot.complete), "cudaEventSynchronize")) {
        fprintf(stderr, "GPU processing failed: %s\n", slot.inputPath.c_str());
        return false;
    }

    float kernelMs[4];
    for (int i = 0; i < 4; ++i) {
        if (!checkCuda(cudaEventElapsedTime(&kernelMs[i], slot.kernelEvents[i], slot.kernelEvents[i + 1]),
                       "cudaEventElapsedTime")) {
            return false;
        }
    }

    if (!stbi_write_bmp(slot.overlayPath.c_str(), slot.width, slot.height, 3, slot.h_overlay.data)) {
        fprintf(stderr, "write failed: %s\n", slot.overlayPath.c_str());
        return false;
    }
    printf("Wrote %s\n", slot.overlayPath.c_str());

    if (!stbi_write_bmp(slot.maskPath.c_str(), slot.width, slot.height, 1, slot.h_mask.data)) {
        fprintf(stderr, "write failed: %s\n", slot.maskPath.c_str());
        return false;
    }
    printf("Wrote %s\n", slot.maskPath.c_str());
    printf("Kernel times for %s (ms): grayscale=%.3f, gaussian=%.3f, edges=%.3f, threshold/overlay=%.3f\n",
           slot.inputPath.c_str(), kernelMs[0], kernelMs[1], kernelMs[2], kernelMs[3]);
    slot.pending = false;
    return true;
}