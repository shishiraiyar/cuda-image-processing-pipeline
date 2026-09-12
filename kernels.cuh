#pragma once

#include <cuda_runtime.h>

__global__ void rgbToGrayscale(unsigned char *input, unsigned char *output, int w, int h);
__global__ void gaussianBlur(unsigned char *input, unsigned char *output, int w, int h);
__global__ void edgeDetection(unsigned char *input, unsigned char *output, int w, int h);
__global__ void thresholdAndOverlay(const unsigned char *original, const unsigned char *edges,
                                    unsigned char *mask, unsigned char *overlay,
                                    int w, int h);
