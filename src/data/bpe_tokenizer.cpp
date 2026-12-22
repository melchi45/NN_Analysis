#include "nn/data/bpe_tokenizer.h"

#include <algorithm>
#include <istream>
#include <ostream>
#include <stdexcept>

#include "nn/data/byte_bpe.h"
#include "nn/data/chat.h"
#include "nn/data/sp_bpe.h"
#include "nn/serialize.h"

namespace nn {

void BpeTokenizer::apply_merge(std::vector<int>& seq, int a, int b, int new_id) {
    size_t w = 0;
    for (size_t r = 0; r < seq.size(); ++r) {
        if (r + 1 < seq.size() && seq[r] == a && seq[r + 1] == b) {
            seq[w++] = new_id;
            ++r;  // skip the second element of the pair
        } else {
            seq[w++] = seq[r];
        }
    }
    seq.resize(w);
}

BpeTokenizer BpeTokenizer::train(const std::string& text, int vocab_size) {
    if (vocab_size > 8192) throw std::invalid_argument("BpeTokenizer: vocab_size must be <= 8192");
    BpeTokenizer t;
    t.base_ = CharTokenizer::build(text);
    const int base = t.base_.vocab_size();
    std::vector<int> seq = t.base_.encode(text);
    const int V = std::max(vocab_size, base);
    // Dense pair counts for the ids that exist so far: index a * n + b.
    // Simple and fast for the vocabularies used here (a few hundred tokens).
    std::vector<int> counts;
    for (int next = base; next < V; ++next) {
        const size_t n = static_cast<size_t>(next);
        counts.assign(n * n, 0);
        for (size_t i = 0; i + 1 < seq.size(); ++i)
            ++counts[static_cast<size_t>(seq[i]) * n + static_cast<size_t>(seq[i + 1])];
        // Most frequent pair; ties go to the smallest (a, b) -> deterministic
        size_t best = 0;
        for (size_t k = 1; k < counts.size(); ++k)
            if (counts[k] > counts[best]) best = k;
        if (counts.empty() || counts[best] < 2) break;  // nothing worth merging
        const int a = static_cast<int>(best / n), b = static_cast<int>(best % n);
        t.merges_.emplace_back(a, b);
        apply_merge(seq, a, b, next);
    }
    t.build_pieces();
    return t;
}

void BpeTokenizer::build_pieces() {
    pieces_.clear();
    for (int i = 0; i < base_.vocab_size(); ++i) pieces_.push_back(base_.decode({i}));
    for (const auto& m : merges_)
        pieces_.push_back(pieces_[static_cast<size_t>(m.first)] + pieces_[static_cast<size_t>(m.second)]);
}

std::vector<int> BpeTokenizer::encode(const std::string& text, bool skip_unknown) const {
    std::vector<int> seq = base_.encode(text, skip_unknown);
    const int base = base_.vocab_size();
    // Applying the merges in training order reproduces the segmentation of
    // the training text exactly.
    for (size_t k = 0; k < merges_.size(); ++k)
        apply_merge(seq, merges_[k].first, merges_[k].second, base + static_cast<int>(k));
    return seq;
}

std::string BpeTokenizer::decode(const std::vector<int>& ids) const {
    std::string s;
    for (int id : ids)
        if (id >= 0 && id < vocab_size()) s += pieces_[static_cast<size_t>(id)];
    return s;
}

void BpeTokenizer::save(std::ostream& out) const {
    base_.save(out);
    io::write_u32(out, static_cast<uint32_t>(merges_.size()));
    for (const auto& m : merges_) {
        io::write_i32(out, m.first);
        io::write_i32(out, m.second);
    }
}

BpeTokenizer BpeTokenizer::load(std::istream& in) {
    BpeTokenizer t;
    t.base_ = CharTokenizer::load(in);
    const uint32_t n = io::read_u32(in);
    for (uint32_t k = 0; k < n; ++k) {
        const int a = io::read_i32(in), b = io::read_i32(in);
        const int limit = t.base_.vocab_size() + static_cast<int>(k);
        if (a < 0 || b < 0 || a >= limit || b >= limit) throw std::runtime_error("bpe: corrupt merge table");
        t.merges_.emplace_back(a, b);
    }
    t.build_pieces();
    return t;
}

std::unique_ptr<Tokenizer> load_tokenizer(const std::string& kind, std::istream& in) {
    if (kind == "char") return std::unique_ptr<Tokenizer>(new CharTokenizer(CharTokenizer::load(in)));
    if (kind == "bpe") return std::unique_ptr<Tokenizer>(new BpeTokenizer(BpeTokenizer::load(in)));
    if (kind == "bytebpe") return std::unique_ptr<Tokenizer>(new ByteBpeTokenizer(ByteBpeTokenizer::load(in)));
    if (kind == "spbpe") return std::unique_ptr<Tokenizer>(new SpBpeTokenizer(SpBpeTokenizer::load(in)));
    if (kind == "chat") return std::unique_ptr<Tokenizer>(new ChatTokenizer(ChatTokenizer::load(in)));
    throw std::runtime_error("unknown tokenizer kind: " + kind);
}

std::unique_ptr<Tokenizer> build_tokenizer(const std::string& kind, const std::string& text, int bpe_vocab) {
    if (kind == "char") return std::unique_ptr<Tokenizer>(new CharTokenizer(CharTokenizer::build(text)));
    if (kind == "bpe") return std::unique_ptr<Tokenizer>(new BpeTokenizer(BpeTokenizer::train(text, bpe_vocab)));
    if (kind == "bytebpe")
        return std::unique_ptr<Tokenizer>(new ByteBpeTokenizer(ByteBpeTokenizer::train(text, bpe_vocab)));
    throw std::invalid_argument("unknown tokenizer: " + kind + " (use char, bpe or bytebpe)");
}

double chars_per_token(const Tokenizer& tok, const std::string& text) {
    const size_t tokens = tok.encode(text, true).size();
    return tokens ? static_cast<double>(utf8_decode(text).size()) / static_cast<double>(tokens) : 1.0;
}

}  // namespace nn
