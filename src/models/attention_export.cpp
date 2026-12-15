#include "nn/models/attention_export.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace nn {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);  // UTF-8 bytes pass through
                }
        }
    }
    return out;
}

}  // namespace

std::vector<std::vector<std::vector<std::vector<real>>>> collect_attention(MiniGPT& model,
                                                                           std::vector<int> ids) {
    const int block = model.context_size();
    if (ids.empty()) throw std::invalid_argument("collect_attention: no tokens");
    if (static_cast<int>(ids.size()) > block) ids.erase(ids.begin(), ids.end() - block);
    const int T = static_cast<int>(ids.size());
    const bool was_training = model.training();
    model.set_training(false);
    model.forward(ids, 1, T);  // each attention layer keeps its weights
    model.set_training(was_training);

    const int L = model.cfg().n_layer, H = model.cfg().n_head;
    std::vector<std::vector<std::vector<std::vector<real>>>> out(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const Tensor& att = model.block(l).attn.attention();  // [1, H, T, T]
        out[static_cast<size_t>(l)].resize(static_cast<size_t>(H));
        for (int h = 0; h < H; ++h) {
            auto& m = out[static_cast<size_t>(l)][static_cast<size_t>(h)];
            m.assign(static_cast<size_t>(T), std::vector<real>(static_cast<size_t>(T)));
            for (int t = 0; t < T; ++t)
                for (int s = 0; s < T; ++s)
                    m[static_cast<size_t>(t)][static_cast<size_t>(s)] =
                        att[((static_cast<size_t>(h)) * T + t) * T + s];
        }
    }
    return out;
}

void export_attention_json(MiniGPT& model, const Tokenizer& tok, const std::vector<int>& ids,
                           const std::string& path) {
    std::vector<int> used = ids;
    const int block = model.context_size();
    if (static_cast<int>(used.size()) > block) used.erase(used.begin(), used.end() - block);
    auto att = collect_attention(model, used);

    std::ofstream js(path);
    if (!js) throw std::runtime_error("cannot write " + path);
    js << "{\n  \"model\": \"" << model.type() << "\",\n";
    js << "  \"layers\": " << att.size() << ",\n  \"heads\": " << (att.empty() ? 0 : att[0].size()) << ",\n";
    js << "  \"tokens\": [";
    for (size_t i = 0; i < used.size(); ++i)
        js << (i ? ", " : "") << "\"" << json_escape(utf8_encode(utf8_decode(tok.decode({used[i]})))) << "\"";
    js << "],\n  \"attention\": [\n";
    char num[32];
    for (size_t l = 0; l < att.size(); ++l) {
        js << "    [\n";
        for (size_t h = 0; h < att[l].size(); ++h) {
            js << "      [";
            for (size_t t = 0; t < att[l][h].size(); ++t) {
                js << (t ? ", " : "") << "[";
                for (size_t s = 0; s < att[l][h][t].size(); ++s) {
                    std::snprintf(num, sizeof(num), "%.4g", static_cast<double>(att[l][h][t][s]));
                    js << (s ? "," : "") << num;
                }
                js << "]";
            }
            js << "]" << (h + 1 < att[l].size() ? "," : "") << "\n";
        }
        js << "    ]" << (l + 1 < att.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
}

}  // namespace nn
