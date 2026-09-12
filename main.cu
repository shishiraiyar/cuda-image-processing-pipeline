#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "pipeline.cuh"

namespace fs = std::filesystem;

int main(int argc, char **argv) {
    if (argc != 3) {
        printf("Usage: %s <input_folder> <output_folder>\n", argv[0]);
        return 1;
    }

    try {
        fs::path inputFolder = argv[1];
        fs::path outputFolder = argv[2];
        std::vector<fs::path> images;

        for (const fs::directory_entry &entry : fs::directory_iterator(inputFolder)) {
            if (!entry.is_regular_file()) continue;

            std::string extension = entry.path().extension().string();
            for (char &letter : extension) {
                letter = std::tolower(static_cast<unsigned char>(letter));
            }
            if (extension == ".bmp") images.push_back(entry.path());
        }
        std::sort(images.begin(), images.end());
        if (images.empty()) {
            fprintf(stderr, "no BMP images found in: %s\n", inputFolder.string().c_str());
            return 1;
        }
        fs::create_directories(outputFolder);

        size_t processed = 0, skipped = 0;
        for (const fs::path &image : images) {
            std::string name = image.stem().string();
            fs::path overlay = outputFolder / (name + "_overlay.bmp");
            fs::path mask = outputFolder / (name + "_mask.bmp");
            ImageResult result = processImage(image.string(), overlay.string(), mask.string());
            if (result == ProcessingFailed) return 1;
            if (result == InvalidImage) {
                ++skipped;
            } else {
                ++processed;
            }
        }
        printf("Processed %zu image(s), skipped %zu invalid image(s).\n", processed, skipped);
        return skipped == 0 ? 0 : 1;
    } catch (const fs::filesystem_error &error) {
        fprintf(stderr, "filesystem error: %s\n", error.what());
        return 1;
    }
}
