#include "nn/models/gpt2_import.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "nn/data/json.h"

namespace nn {

std::map<std::string, SafeTensor> read_safetensors(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    unsigned char b8[8];
    if (!in.read(reinterpret_cast<char*>(b8), 8)) throw std::runtime_error(path + ": too short");
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | b8[i];
    if (n > (uint64_t(1) << 30)) throw std::runtime_error(path + ": header too large");
    std::string header(static_cast<size_t>(n), '\0');
    if (!in.read(&header[0], static_cast<std::streamsize>(n))) throw std::runtime_error(path + ": truncated header");
    const json::Value h = json::parse(header);
    if (!h.is_object()) throw std::runtime_error(path + ": header is not an object");
    const std::streamoff base = static_cast<std::streamoff>(8 + n);

    std::map<std::string, SafeTensor> out;
    for (const auto& kv : h.members) {
        if (kv.first == "__metadata__") continue;
        const json::Value* dtype = kv.second.find("dtype");
        const json::Value* shape = kv.second.find("shape");
        const json::Value* offs = kv.second.find("data_offsets");
        if (!dtype || !shape || !offs || !shape->is_array() || !offs->is_array() || offs->items.size() != 2)
            throw std::runtime_error(path + ": malformed entry " + kv.first);
        if (dtype->text != "F32") throw std::runtime_error(path + ": " + kv.first + " is " + dtype->text + ", only F32 is supported");
        SafeTensor t;
        size_t numel = 1;
        for (const json::Value& d : shape->items) {
            const long v = std::stol(d.text);
            if (v < 0 || v > (1L << 30)) throw std::runtime_error(path + ": bad shape in " + kv.first);
            t.shape.push_back(static_cast<int>(v));
            numel *= static_cast<size_t>(v);
        }
        const unsigned long long begin = std::stoull(offs->items[0].text), end = std::stoull(offs->items[1].text);
        if (end < begin || end - begin != numel * 4) throw std::runtime_error(path + ": size mismatch in " + kv.first);
        t.data.resize(numel);
        in.seekg(base + static_cast<std::streamoff>(begin));
        if (numel && !in.read(reinterpret_cast<char*>(t.data.data()), static_cast<std::streamsize>(numel * 4)))
            throw std::runtime_error(path + ": truncated data in " + kv.first);
        std::string name = kv.first;
        if (name.compare(0, 12, "transformer.") == 0) name = name.substr(12);
        out[name] = std::move(t);
    }
    return out;
}

namespace {

const SafeTensor& Get(const std::map<std::string, SafeTensor>& t, const std::string& name) {
    auto it = t.find(name);
    if (it == t.end()) throw std::runtime_error("gpt2 weights: missing tensor " + name);
    return it->second;
}

// dst [rows, cols] <- src; transpose: src is [cols, rows]. rows may be fewer
// than src has (wpe cut to block_size).
void Copy(Parameter& p, const SafeTensor& s, bool transpose) {
    const std::vector<int>& d = p.value.shape();
    const size_t rows = static_cast<size_t>(d[0]);
    const size_t cols = d.size() > 1 ? static_cast<size_t>(d[1]) : 1;
    const size_t s0 = static_cast<size_t>(s.shape[0]);
    const size_t s1 = s.shape.size() > 1 ? static_cast<size_t>(s.shape[1]) : 1;
    const bool ok = d.size() == s.shape.size() && (transpose ? (s0 == cols && s1 == rows) : (s0 >= rows && s1 == cols));
    if (!ok) throw std::runtime_error("gpt2 weights: shape mismatch for " + p.name);
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            p.value[r * cols + c] = static_cast<real>(transpose ? s.data[c * s1 + r] : s.data[r * s1 + c]);
}

}  // namespace

GPTConfig gpt2_config(const std::map<std::string, SafeTensor>& t, int n_head, int block_size) {
    const SafeTensor& wte = Get(t, "wte.weight");
    const SafeTensor& wpe = Get(t, "wpe.weight");
    GPTConfig c;
    c.vocab_size = wte.shape[0];
    c.n_embd = wte.shape[1];
    c.n_layer = 0;
    while (t.count("h." + std::to_string(c.n_layer) + ".ln_1.weight")) ++c.n_layer;
    c.n_head = n_head > 0 ? n_head : c.n_embd / 64;
    c.block_size = block_size > 0 ? block_size : wpe.shape[0];
    if (c.block_size > wpe.shape[0]) throw std::runtime_error("gpt2: block_size exceeds the learned positions");
    if (c.n_layer == 0 || c.n_head <= 0 || c.n_embd % c.n_head != 0) throw std::runtime_error("gpt2: unexpected tensor shapes");
    c.tie_weights = 1;
    c.dropout_permille = 0;
    c.rope = 0;
    return c;
}

void load_gpt2_weights(MiniGPT& model, const std::map<std::string, SafeTensor>& t) {
    std::map<std::string, Parameter*> params;
    for (Parameter* p : model.parameters()) params[p->name] = p;
    auto P = [&](const std::string& name) -> Parameter& {
        auto it = params.find(name);
        if (it == params.end()) throw std::runtime_error("gpt2 import: model has no parameter " + name);
        return *it->second;
    };
    Copy(P("wte.weight"), Get(t, "wte.weight"), false);
    Copy(P("wpe.weight"), Get(t, "wpe.weight"), false);
    for (int i = 0; i < model.cfg().n_layer; ++i) {
        const std::string g = "h." + std::to_string(i) + ".", m = "h" + std::to_string(i) + ".";
        Copy(P(m + "ln1.gamma"), Get(t, g + "ln_1.weight"), false);
        Copy(P(m + "ln1.beta"), Get(t, g + "ln_1.bias"), false);
        Copy(P(m + "attn.qkv.weight"), Get(t, g + "attn.c_attn.weight"), true);
        Copy(P(m + "attn.qkv.bias"), Get(t, g + "attn.c_attn.bias"), false);
        Copy(P(m + "attn.proj.weight"), Get(t, g + "attn.c_proj.weight"), true);
        Copy(P(m + "attn.proj.bias"), Get(t, g + "attn.c_proj.bias"), false);
        Copy(P(m + "ln2.gamma"), Get(t, g + "ln_2.weight"), false);
        Copy(P(m + "ln2.beta"), Get(t, g + "ln_2.bias"), false);
        Copy(P(m + "fc.weight"), Get(t, g + "mlp.c_fc.weight"), true);
        Copy(P(m + "fc.bias"), Get(t, g + "mlp.c_fc.bias"), false);
        Copy(P(m + "fc_proj.weight"), Get(t, g + "mlp.c_proj.weight"), true);
        Copy(P(m + "fc_proj.bias"), Get(t, g + "mlp.c_proj.bias"), false);
    }
    Copy(P("ln_f.gamma"), Get(t, "ln_f.weight"), false);
    Copy(P("ln_f.beta"), Get(t, "ln_f.bias"), false);
    if (params.size() != static_cast<size_t>(4 + 12 * model.cfg().n_layer))
        throw std::runtime_error("gpt2 import: the model has parameters GPT-2 does not fill");
}

}  // namespace nn
