#pragma once

#include <string>

enum ImageResult {
    ImageProcessed,
    InvalidImage,
    ProcessingFailed
};

ImageResult processImage(const std::string &inPath, const std::string &outPath,
                         const std::string &maskPath);
