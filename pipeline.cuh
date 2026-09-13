#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <string>

enum ImageResult {
    ImageSubmitted,
    InvalidImage,
    ProcessingFailed
};

struct DeviceBuffer {
    unsigned char *data = nullptr;
    ~DeviceBuffer();
};

struct PinnedBuffer {
    unsigned char *data = nullptr;
    ~PinnedBuffer();
};

struct FrameSlot {
    DeviceBuffer d_img, d_gray, d_blur, d_edge, d_mask, d_overlay;
    PinnedBuffer h_img, h_mask, h_overlay;
    cudaStream_t stream = nullptr;
    cudaEvent_t complete = nullptr;
    cudaEvent_t kernelEvents[5] = {};
    size_t capacityPixels = 0;
    size_t pixelCount = 0;
    int width = 0, height = 0;
    std::string inputPath, overlayPath, maskPath;
    bool pending = false;

    ~FrameSlot();
};

bool inspectImage(const std::string &path, size_t &pixelCount);
bool initializeSlot(FrameSlot &slot, size_t maxPixels);
ImageResult submitImage(FrameSlot &slot, const std::string &inPath,
                        const std::string &outPath, const std::string &maskPath);
bool finishImage(FrameSlot &slot);
