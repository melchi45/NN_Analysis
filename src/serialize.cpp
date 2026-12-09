#include "nn/serialize.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

#include "nn/data/tokenizer.h"

namespace nn {
namespace io {

namespace {
// Explicit little-endian byte order so checkpoints are portable.
void put_bytes(std::ostream& out, uint32_t v) {
    unsigned char b[4] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8),
                          static_cast<unsigned char>(v >> 16), static_cast<unsigned char>(v >> 24)};
    out.write(reinterpret_cast<const char*>(b), 4);
}
uint32_t get_bytes(std::istream& in) {
    unsigned char b[4];
    in.read(reinterpret_cast<char*>(b), 4);
    if (!in) throw std::runtime_error("checkpoint: unexpected end of file");
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
           (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
}
}  // namespace

void write_u32(std::ostream& out, uint32_t v) { put_bytes(out, v); }
uint32_t read_u32(std::istream& in) { return get_bytes(in); }
void write_i32(std::ostream& out, int32_t v) { put_bytes(out, static_cast<uint32_t>(v)); }
int32_t read_i32(std::istream& in) { return static_cast<int32_t>(get_bytes(in)); }

void write_string(std::ostream& out, const std::string& s) {
    write_u32(out, static_cast<uint32_t>(s.size()));
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string read_string(std::istream& in) {
    const uint32_t n = read_u32(in);
    if (n > (1u << 20)) throw std::runtime_error("checkpoint: corrupt string length");
    std::string s(n, '\0');
    in.read(&s[0], static_cast<std::streamsize>(n));
    if (!in) throw std::runtime_error("checkpoint: unexpected end of file");
    return s;
}

}  // namespace io

namespace {
const char kMagic[4] = {'N', 'N', 'C', 'K'};
const uint32_t kVersion = 1;

void read_header(std::istream& in, CheckpointHeader& header, CharTokenizer& tok) {
    char magic[4];
    in.read(magic, 4);
    if (!in || std::memcmp(magic, kMagic, 4) != 0) throw std::runtime_error("not an NNCK checkpoint");
    const uint32_t version = io::read_u32(in);
    if (version != kVersion) throw std::runtime_error("unsupported checkpoint version");
    header.model_type = io::read_string(in);
    header.config.clear();
    const uint32_t n = io::read_u32(in);
    for (uint32_t i = 0; i < n; ++i) {
        std::string k = io::read_string(in);
        header.config[k] = io::read_i32(in);
    }
    tok = CharTokenizer::load(in);
}
}  // namespace

void save_checkpoint(const std::string& path, const CheckpointHeader& header,
                     const CharTokenizer& tokenizer, const std::vector<Parameter*>& params) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(kMagic, 4);
    io::write_u32(out, kVersion);
    io::write_string(out, header.model_type);
    io::write_u32(out, static_cast<uint32_t>(header.config.size()));
    for (const auto& kv : header.config) {
        io::write_string(out, kv.first);
        io::write_i32(out, kv.second);
    }
    tokenizer.save(out);
    io::write_u32(out, static_cast<uint32_t>(params.size()));
    for (const Parameter* p : params) {
        io::write_string(out, p->name);
        io::write_u32(out, static_cast<uint32_t>(p->value.ndim()));
        for (int d : p->value.shape()) io::write_i32(out, d);
        for (size_t i = 0; i < p->value.size(); ++i) {
            const float f = static_cast<float>(p->value[i]);
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            io::write_u32(out, bits);
        }
    }
    if (!out) throw std::runtime_error("error while writing " + path);
}

void read_checkpoint_header(const std::string& path, CheckpointHeader& header,
                            CharTokenizer& tokenizer) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    read_header(in, header, tokenizer);
}

void load_checkpoint_params(const std::string& path, const std::vector<Parameter*>& params) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    CheckpointHeader header;
    CharTokenizer tok;
    read_header(in, header, tok);
    const uint32_t n = io::read_u32(in);
    if (n != params.size()) throw std::runtime_error("checkpoint: parameter count mismatch");
    for (Parameter* p : params) {
        const std::string name = io::read_string(in);
        if (name != p->name) throw std::runtime_error("checkpoint: expected " + p->name + ", found " + name);
        const uint32_t nd = io::read_u32(in);
        std::vector<int> shape(nd);
        for (uint32_t d = 0; d < nd; ++d) shape[d] = io::read_i32(in);
        if (shape != p->value.shape()) throw std::runtime_error("checkpoint: shape mismatch for " + name);
        for (size_t i = 0; i < p->value.size(); ++i) {
            const uint32_t bits = io::read_u32(in);
            float f;
            std::memcpy(&f, &bits, 4);
            p->value[i] = static_cast<real>(f);
        }
    }
}

}  // namespace nn
