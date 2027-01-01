// Pictures as camera programs send them: base64 of a baseline JPEG.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nn {

struct Picture {
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;  // rows from the top, 3 bytes a pixel
};

// Throws std::runtime_error on other characters.
std::vector<uint8_t> decode_base64(const std::string& text);

// Baseline (sequential, 8 bit, Huffman) JPEG in gray or YCbCr with any
// sub-sampling: what browsers and cameras write. Progressive files, and more
// than max_pixels, throw std::runtime_error, as does a damaged file.
Picture decode_jpeg(const std::vector<uint8_t>& data, int max_pixels = 40000000);

// A file of at most 64 MB with such a JPEG; errors name the file.
Picture read_jpeg(const std::string& path);

// Each new pixel is the mean of what it covers; enlarged, the nearest one.
Picture resize(const Picture& from, int width, int height);

}  // namespace nn
