#include "nn/analyst/picture.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace nn {

std::vector<uint8_t> decode_base64(const std::string& text) {
    std::vector<uint8_t> out;
    out.reserve(text.size() / 4 * 3);
    uint32_t bits = 0;
    int n = 0;
    for (const char c : text) {
        int v = -1;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+') v = 62;
        else if (c == '/') v = 63;
        else if (c == '=') break;
        else if (c == '\n' || c == '\r') continue;
        else throw std::runtime_error("picture: not base64");
        bits = bits << 6 | static_cast<uint32_t>(v);
        n += 6;
        if (n >= 8) {
            n -= 8;
            out.push_back(static_cast<uint8_t>(bits >> n));
        }
    }
    return out;
}

namespace {

// ITU-T T.81: the sections are named where they are used.
const uint8_t kZigZag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
                             41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                             30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

[[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("JPEG: ") + what); }

struct Huffman {
    bool defined = false;
    int first_code[17] = {}, first_value[17] = {}, count[17] = {};
    std::vector<uint8_t> values;

    void build(const uint8_t* counts) {  // C.2
        int code = 0, value = 0;
        for (int length = 1; length <= 16; ++length) {
            first_code[length] = code;
            first_value[length] = value;
            count[length] = counts[length - 1];
            code += count[length];
            if (code > 1 << length) fail("wrong Huffman table");
            value += count[length];
            code <<= 1;
        }
        defined = true;
    }
};

struct Component {
    int id = 0, h = 1, v = 1, table = 0;  // sampling factors, quantization table
    int dc = 0, ac = 0;                   // Huffman tables
    int previous = 0;
    int stride = 0, rows = 0;
    std::vector<uint8_t> samples;
};

class Jpeg {
public:
    Jpeg(const std::vector<uint8_t>& d, int max_pixels) : d_(d), max_pixels_(max_pixels) {
        for (int x = 0; x < 8; ++x)
            for (int u = 0; u < 8; ++u)
                cosine_[x][u] = static_cast<float>((u == 0 ? std::sqrt(0.125) : 0.5) * std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16));
    }

    Picture decode() {
        if (d_.size() < 4 || d_[0] != 0xFF || d_[1] != 0xD8) fail("not a JPEG file");
        i_ = 2;
        for (;;) {
            int marker = next_marker();
            if (marker == 0xD9) fail("no picture");
            const size_t length = word(i_);
            if (length < 2 || i_ + length > d_.size()) fail("damaged");
            const size_t begin = i_ + 2, end = i_ + length;
            i_ = end;
            if (marker == 0xDB) quantization(begin, end);
            else if (marker == 0xC4) huffman(begin, end);
            else if (marker == 0xC0 || marker == 0xC1) frame(begin, end);
            else if (marker >= 0xC2 && marker <= 0xCF && marker != 0xC8 && marker != 0xCC) fail("progressive and other special kinds are not read");
            else if (marker == 0xDD) {
                if (end - begin < 2) fail("damaged");
                restart_ = static_cast<int>(word(begin));
            } else if (marker == 0xDA) {
                scan(begin, end);
                return picture();
            }
        }
    }

private:
    size_t word(size_t at) const {
        if (at + 2 > d_.size()) fail("damaged");
        return static_cast<size_t>(d_[at]) << 8 | d_[at + 1];
    }

    int next_marker() {
        while (i_ + 1 < d_.size()) {
            if (d_[i_] == 0xFF && d_[i_ + 1] != 0xFF && d_[i_ + 1] != 0) {
                i_ += 2;
                return d_[i_ - 1];
            }
            ++i_;
        }
        fail("ends too early");
    }

    void quantization(size_t i, size_t end) {  // B.2.4.1
        while (i < end) {
            const int wide = d_[i] >> 4, n = d_[i] & 15;
            ++i;
            if (n > 3 || wide > 1 || i + static_cast<size_t>(64 * (wide + 1)) > end) fail("wrong quantization table");
            for (int k = 0; k < 64; ++k, i += static_cast<size_t>(wide + 1)) quant_[n][kZigZag[k]] = wide ? static_cast<int>(word(i)) : d_[i];
            has_quant_[n] = true;
        }
    }

    void huffman(size_t i, size_t end) {  // B.2.4.2
        while (i < end) {
            if (i + 17 > end) fail("wrong Huffman table");
            const int kind = d_[i] >> 4, n = d_[i] & 15;
            if (kind > 1 || n > 3) fail("wrong Huffman table");
            Huffman& t = tables_[kind][n];
            size_t total = 0;
            for (size_t k = 1; k <= 16; ++k) total += d_[i + k];
            if (total > 256 || i + 17 + total > end) fail("wrong Huffman table");
            t.build(&d_[i + 1]);
            t.values.assign(d_.begin() + static_cast<std::ptrdiff_t>(i + 17), d_.begin() + static_cast<std::ptrdiff_t>(i + 17 + total));
            i += 17 + total;
        }
    }

    void frame(size_t i, size_t end) {  // B.2.2
        if (!parts_.empty() || end - i < 6 || d_[i] != 8) fail("not 8 bit");
        height_ = static_cast<int>(word(i + 1));
        width_ = static_cast<int>(word(i + 3));
        const size_t n = d_[i + 5];
        if (width_ == 0 || height_ == 0 || static_cast<long long>(width_) * height_ > max_pixels_) fail("too large or without a size");
        if ((n != 1 && n != 3) || end - i < 6 + 3 * n) fail("neither gray nor YCbCr");
        for (size_t k = 0; k < n; ++k) {
            const size_t at = i + 6 + 3 * k;
            Component c;
            c.id = d_[at];
            c.h = d_[at + 1] >> 4;
            c.v = d_[at + 1] & 15;
            c.table = d_[at + 2];
            if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4 || c.table > 3) fail("damaged");
            hmax_ = std::max(hmax_, c.h);
            vmax_ = std::max(vmax_, c.v);
            parts_.push_back(c);
        }
        if (n == 1) parts_[0].h = parts_[0].v = hmax_ = vmax_ = 1;  // one block a unit (A.2.2)
        across_ = (width_ + 8 * hmax_ - 1) / (8 * hmax_);
        down_ = (height_ + 8 * vmax_ - 1) / (8 * vmax_);
        for (Component& c : parts_) {
            c.stride = across_ * c.h * 8;
            c.rows = down_ * c.v * 8;
            c.samples.assign(static_cast<size_t>(c.stride) * static_cast<size_t>(c.rows), 128);
        }
    }

    int bit() {
        if (left_ == 0) {
            if (i_ >= d_.size()) fail("ends too early");
            bits_ = d_[i_];
            if (bits_ == 0xFF) {
                if (i_ + 1 >= d_.size() || d_[i_ + 1] != 0) fail("ends too early");  // a marker
                ++i_;
            }
            ++i_;
            left_ = 8;
        }
        --left_;
        return bits_ >> left_ & 1;
    }

    int receive(int n) {  // F.2.2.1, a signed number of n bits
        int v = 0;
        for (int k = 0; k < n; ++k) v = v << 1 | bit();
        return n > 0 && v < 1 << (n - 1) ? v - (1 << n) + 1 : v;
    }

    int symbol(const Huffman& t) {  // F.2.2.3
        int code = 0;
        for (int length = 1; length <= 16; ++length) {
            code = code << 1 | bit();
            const int k = code - t.first_code[length];
            if (k >= 0 && k < t.count[length]) return t.values[static_cast<size_t>(t.first_value[length] + k)];
        }
        fail("damaged");
    }

    void block(Component& c, int column, int row) {
        float f[64] = {};
        const int* q = quant_[c.table];
        const int size = symbol(tables_[0][c.dc]);
        if (size > 15) fail("damaged");
        c.previous += receive(size);
        f[0] = static_cast<float>(c.previous * q[0]);
        for (int k = 1; k < 64; ++k) {
            const int s = symbol(tables_[1][c.ac]);
            const int zeros = s >> 4, bits = s & 15;
            if (bits == 0) {
                if (zeros != 15) break;
                k += 15;
                continue;
            }
            k += zeros;
            if (k > 63) fail("damaged");
            const int at = kZigZag[k];
            f[at] = static_cast<float>(receive(bits) * q[at]);
        }
        // A.3.3, first along the rows, then along the columns.
        float half[64];
        for (int v = 0; v < 8; ++v)
            for (int x = 0; x < 8; ++x) {
                float sum = 0;
                for (int u = 0; u < 8; ++u) sum += cosine_[x][u] * f[v * 8 + u];
                half[v * 8 + x] = sum;
            }
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 8; ++x) {
                float sum = 128.5f;
                for (int v = 0; v < 8; ++v) sum += cosine_[y][v] * half[v * 8 + x];
                c.samples[static_cast<size_t>(row + y) * static_cast<size_t>(c.stride) + static_cast<size_t>(column + x)] =
                    static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum)));
            }
    }

    void scan(size_t i, size_t end) {  // B.2.3: all components in one scan
        if (parts_.empty() || d_[i] != parts_.size() || end - i < 1 + 2 * parts_.size()) fail("components in several scans are not read");
        for (size_t k = 0; k < parts_.size(); ++k) {
            Component& c = parts_[k];
            if (d_[i + 1 + 2 * k] != c.id) fail("damaged");
            c.dc = d_[i + 2 + 2 * k] >> 4;
            c.ac = d_[i + 2 + 2 * k] & 15;
            if (c.dc > 3 || c.ac > 3 || !tables_[0][c.dc].defined || !tables_[1][c.ac].defined || !has_quant_[c.table]) fail("a table is missing");
        }
        const int units = across_ * down_;
        for (int unit = 0; unit < units; ++unit) {
            if (restart_ > 0 && unit > 0 && unit % restart_ == 0) {
                left_ = 0;
                const int marker = next_marker();
                if (marker < 0xD0 || marker > 0xD7) fail("damaged");
                for (Component& c : parts_) c.previous = 0;
            }
            for (Component& c : parts_)
                for (int v = 0; v < c.v; ++v)
                    for (int h = 0; h < c.h; ++h) block(c, (unit % across_ * c.h + h) * 8, (unit / across_ * c.v + v) * 8);
        }
    }

    Picture picture() const {
        Picture p;
        p.width = width_;
        p.height = height_;
        p.rgb.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 3);
        const auto sample = [&](const Component& c, int x, int y) {
            return static_cast<float>(c.samples[static_cast<size_t>(y * c.v / vmax_) * static_cast<size_t>(c.stride) + static_cast<size_t>(x * c.h / hmax_)]);
        };
        const auto byte = [](float v) { return static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, v + 0.5f))); };
        uint8_t* out = p.rgb.data();
        for (int y = 0; y < height_; ++y)
            for (int x = 0; x < width_; ++x, out += 3) {
                const float l = sample(parts_[0], x, y);
                if (parts_.size() == 1) {
                    out[0] = out[1] = out[2] = byte(l);
                    continue;
                }
                const float cb = sample(parts_[1], x, y) - 128, cr = sample(parts_[2], x, y) - 128;  // JFIF
                out[0] = byte(l + 1.402f * cr);
                out[1] = byte(l - 0.344136f * cb - 0.714136f * cr);
                out[2] = byte(l + 1.772f * cb);
            }
        return p;
    }

    const std::vector<uint8_t>& d_;
    const int max_pixels_;
    size_t i_ = 0;
    int quant_[4][64] = {};
    bool has_quant_[4] = {};
    Huffman tables_[2][4];
    std::vector<Component> parts_;
    int width_ = 0, height_ = 0, hmax_ = 1, vmax_ = 1, across_ = 0, down_ = 0, restart_ = 0;
    int bits_ = 0, left_ = 0;
    float cosine_[8][8];
};

}  // namespace

Picture decode_jpeg(const std::vector<uint8_t>& data, int max_pixels) { return Jpeg(data, max_pixels).decode(); }

Picture resize(const Picture& from, int width, int height) {
    // Which old pixels a new one covers, and how much of each.
    struct Part { int at; float weight; };
    const auto parts = [](int old_size, int new_size) {
        std::vector<std::vector<Part>> all(static_cast<size_t>(new_size));
        const double step = static_cast<double>(old_size) / new_size;
        for (int i = 0; i < new_size; ++i) {
            const double begin = i * step, end = std::min<double>(old_size, begin + step);
            if (step <= 1) {
                all[static_cast<size_t>(i)].push_back({std::min(old_size - 1, static_cast<int>((i + 0.5) * step)), 1});
                continue;
            }
            for (int k = static_cast<int>(begin); k < old_size && k < end; ++k)
                all[static_cast<size_t>(i)].push_back({k, static_cast<float>((std::min<double>(end, k + 1) - std::max<double>(begin, k)) / (end - begin))});
        }
        return all;
    };
    const auto columns = parts(from.width, width), rows = parts(from.height, height);
    Picture p;
    p.width = width;
    p.height = height;
    p.rgb.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    std::vector<float> line(static_cast<size_t>(width) * 3);
    for (size_t y = 0; y < rows.size(); ++y) {
        std::fill(line.begin(), line.end(), 0.5f);
        for (const Part& r : rows[y]) {
            const uint8_t* source = &from.rgb[static_cast<size_t>(r.at) * static_cast<size_t>(from.width) * 3];
            for (size_t x = 0; x < columns.size(); ++x)
                for (const Part& c : columns[x])
                    for (size_t k = 0; k < 3; ++k) line[x * 3 + k] += r.weight * c.weight * source[static_cast<size_t>(c.at) * 3 + k];
        }
        for (size_t x = 0; x < line.size(); ++x) p.rgb[y * line.size() + x] = static_cast<uint8_t>(std::min(255.0f, line[x]));
    }
    return p;
}

Picture read_jpeg(const std::string& path) {
    constexpr std::streamoff kMaxBytes = 64 * 1024 * 1024;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    if (in.tellg() > kMaxBytes) throw std::runtime_error(path + " is larger than 64 MB");
    in.seekg(0);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    try {
        return decode_jpeg(std::vector<uint8_t>(bytes.begin(), bytes.end()));
    } catch (const std::exception& e) {
        throw std::runtime_error(path + ": " + e.what());
    }
}

}  // namespace nn
