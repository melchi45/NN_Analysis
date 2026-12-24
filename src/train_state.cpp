#include "nn/train_state.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "nn/serialize.h"

namespace nn {

namespace {
const char kMagic[4] = {'N', 'N', 'S', 'T'};
const uint32_t kVersion = 2;  // 2 added the precision and the loss scaler
}  // namespace

void save_train_state(const std::string& path, const TrainProgress& progress, const Rng& rng,
                      const std::vector<Parameter*>& params, const Optimizer& opt) {
    // Write to a temporary file first so an interrupted write never destroys
    // the previous good state.
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write " + tmp);
        out.write(kMagic, 4);
        io::write_u32(out, kVersion);
        io::write_u64(out, static_cast<uint64_t>(progress.step));
        io::write_f64(out, progress.best_val);
        io::write_i32(out, progress.best_step);
        io::write_string(out, progress.precision);
        io::write_f64(out, progress.loss_scale);
        io::write_i32(out, progress.scale_good);
        io::write_u64(out, static_cast<uint64_t>(progress.scale_skipped));
        io::write_string(out, rng.save_state());
        io::write_string(out, opt.kind());
        io::write_u32(out, static_cast<uint32_t>(params.size()));
        for (const Parameter* p : params) {
            io::write_string(out, p->name);
            io::write_tensor_exact(out, p->value);
        }
        opt.save_state(out);
        if (!out) throw std::runtime_error("error while writing " + tmp);
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + tmp);
}

void load_train_state(const std::string& path, TrainProgress& progress, Rng& rng,
                      const std::vector<Parameter*>& params, Optimizer& opt) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[4];
    in.read(magic, 4);
    if (!in || std::memcmp(magic, kMagic, 4) != 0) throw std::runtime_error(path + ": not an NNST state file");
    const uint32_t version = io::read_u32(in);
    if (version < 1 || version > kVersion) throw std::runtime_error(path + ": unsupported state version");
    progress.step = static_cast<long long>(io::read_u64(in));
    progress.best_val = io::read_f64(in);
    progress.best_step = io::read_i32(in);
    progress.precision = "fp32";
    progress.loss_scale = 0;
    progress.scale_good = 0;
    progress.scale_skipped = 0;
    if (version >= 2) {
        progress.precision = io::read_string(in);
        progress.loss_scale = io::read_f64(in);
        progress.scale_good = io::read_i32(in);
        progress.scale_skipped = static_cast<long long>(io::read_u64(in));
    }
    rng.load_state(io::read_string(in));
    const std::string kind = io::read_string(in);
    if (kind != opt.kind()) throw std::runtime_error(path + ": optimizer is " + kind + ", not " + opt.kind());
    if (io::read_u32(in) != params.size()) throw std::runtime_error(path + ": parameter count mismatch");
    for (Parameter* p : params) {
        const std::string name = io::read_string(in);
        if (name != p->name) throw std::runtime_error(path + ": expected " + p->name + ", found " + name);
        io::read_tensor_exact(in, p->value);
    }
    opt.load_state(in);
}

unsigned long long parameter_checksum(const std::vector<Parameter*>& params) {
    unsigned long long h = 1469598103934665603ULL;  // FNV-1a 64-bit
    for (const Parameter* p : params) {
        const unsigned char* b = reinterpret_cast<const unsigned char*>(p->value.data());
        const size_t n = p->value.size() * sizeof(real);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    }
    return h;
}

}  // namespace nn
