#include "nn/data/sp_bpe.h"

#include <algorithm>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>

#include "nn/data/json.h"
#include "nn/serialize.h"

namespace nn {

namespace {

struct NfkcEntry {
    uint32_t cp;
    const char* utf8;
};
struct ComposePair {
    uint32_t a, b, c;
};
#include "nfkc_table.inc"

constexpr uint32_t kMeta = 0x2581;  // "▁"

uint64_t Key(uint32_t a, uint32_t b) { return (static_cast<uint64_t>(a) << 32) | b; }

const std::unordered_map<uint64_t, uint32_t>& ComposeMap() {
    static const std::unordered_map<uint64_t, uint32_t> m = [] {
        std::unordered_map<uint64_t, uint32_t> r;
        for (const ComposePair& p : kCompose) r[Key(p.a, p.b)] = p.c;
        return r;
    }();
    return m;
}

const char* NfkcOf(uint32_t cp) {
    const NfkcEntry* end = kNfkcMap + sizeof(kNfkcMap) / sizeof(kNfkcMap[0]);
    const NfkcEntry* it =
        std::lower_bound(kNfkcMap, end, cp, [](const NfkcEntry& e, uint32_t c) { return e.cp < c; });
    return it != end && it->cp == cp ? it->utf8 : nullptr;
}

std::string Utf8(uint32_t cp) { return utf8_encode({cp}); }

}  // namespace

std::string nfkc(const std::string& text) {
    std::vector<uint32_t> mapped;
    mapped.reserve(text.size());
    for (uint32_t cp : utf8_decode(text)) {
        if (cp < 0xA0) {
            mapped.push_back(cp);
        } else if (const char* m = NfkcOf(cp)) {
            for (uint32_t c : utf8_decode(m)) mapped.push_back(c);
        } else {
            mapped.push_back(cp);
        }
    }
    const auto& compose = ComposeMap();
    std::vector<uint32_t> out;
    out.reserve(mapped.size());
    for (uint32_t c : mapped) {
        if (!out.empty()) {
            uint32_t& last = out.back();
            if (last >= 0x1100 && last <= 0x1112 && c >= 0x1161 && c <= 0x1175) {  // L + V
                last = 0xAC00 + ((last - 0x1100) * 21 + (c - 0x1161)) * 28;
                continue;
            }
            if (last >= 0xAC00 && last <= 0xD7A3 && (last - 0xAC00) % 28 == 0 && c >= 0x11A8 && c <= 0x11C2) {
                last += c - 0x11A7;  // LV + T
                continue;
            }
            if (c >= 0x300) {
                auto it = compose.find(Key(last, c));
                if (it != compose.end()) {
                    last = it->second;
                    continue;
                }
            }
        }
        out.push_back(c);
    }
    return utf8_encode(out);
}

// ---------------------------------------------------------------------------
// SpBpeTokenizer
// ---------------------------------------------------------------------------
namespace {

bool IsControl(const std::string& s) { return s.size() > 2 && s.front() == '<' && s.back() == '>'; }

const json::Value* FindMetaspace(const json::Value& v) {
    const json::Value* type = v.find("type");
    if (type && type->text == "Metaspace") return &v;
    if (type && type->text == "Sequence") {
        if (const json::Value* list = v.find("pretokenizers"))
            for (const json::Value& p : list->items)
                if (const json::Value* m = FindMetaspace(p)) return m;
    }
    return nullptr;
}

bool HasNfkc(const json::Value& v) {
    const json::Value* type = v.find("type");
    if (!type) return false;
    if (type->text == "NFKC") return true;
    if (type->text == "Sequence")
        if (const json::Value* list = v.find("normalizers"))
            for (const json::Value& n : list->items)
                if (HasNfkc(n)) return true;
    return false;
}

void CheckNormalizer(const json::Value& v) {
    const json::Value* type = v.find("type");
    if (!type) return;
    if (type->text == "Sequence") {
        if (const json::Value* list = v.find("normalizers"))
            for (const json::Value& n : list->items) CheckNormalizer(n);
        return;
    }
    if (type->text == "NFKC") return;
    if (type->text == "BertNormalizer") {
        for (const char* k : {"lowercase", "strip_accents", "handle_chinese_chars", "clean_text"}) {
            const json::Value* f = v.find(k);
            if (f && f->type == json::Value::kBool && f->boolean)
                throw std::runtime_error(std::string("tokenizer.json: BertNormalizer with ") + k + " is not supported");
        }
        return;
    }
    throw std::runtime_error("tokenizer.json: normalizer " + type->text + " is not supported");
}

}  // namespace

SpBpeTokenizer SpBpeTokenizer::from_hf_json(const std::string& json_text) {
    const json::Value root = json::parse(json_text);
    const json::Value* model = root.find("model");
    if (!model || !model->is_object()) throw std::runtime_error("tokenizer.json: no model");
    if (const json::Value* type = model->find("type"))
        if (type->is_string() && type->text != "BPE") throw std::runtime_error("tokenizer.json: model is " + type->text + ", not BPE");
    const json::Value* vocab = model->find("vocab");
    const json::Value* merges = model->find("merges");
    if (!vocab || !vocab->is_object() || !merges || !merges->is_array())
        throw std::runtime_error("tokenizer.json: model needs vocab and merges");
    const json::Value* pre = root.find("pre_tokenizer");
    const json::Value* meta = pre ? FindMetaspace(*pre) : nullptr;
    if (!meta) throw std::runtime_error("tokenizer.json: no Metaspace pre-tokenizer (not a \"▁\" vocabulary)");
    const json::Value* rep = meta->find("replacement");
    if (rep && rep->text != Utf8(kMeta)) throw std::runtime_error("tokenizer.json: Metaspace replacement is not U+2581");
    if (const json::Value* aps = meta->find("add_prefix_space"))
        if (aps->type == json::Value::kBool && !aps->boolean)
            throw std::runtime_error("tokenizer.json: Metaspace without add_prefix_space is not supported");
    const json::Value* norm = root.find("normalizer");
    if (norm && norm->is_object()) CheckNormalizer(*norm);

    SpBpeTokenizer t;
    t.nfkc_ = norm && norm->is_object() && HasNfkc(*norm);
    size_t n = 0;
    for (const auto& kv : vocab->members) n = std::max(n, static_cast<size_t>(std::stoul(kv.second.text)) + 1);
    if (n == 0 || n > (1u << 24)) throw std::runtime_error("tokenizer.json: bad vocabulary");
    t.pieces_.assign(n, std::string());
    for (const auto& kv : vocab->members) t.pieces_[std::stoul(kv.second.text)] = kv.first;
    t.to_id_.clear();
    for (size_t i = 0; i < n; ++i)
        if (!t.pieces_[i].empty()) t.to_id_[t.pieces_[i]] = static_cast<int>(i);

    if (const json::Value* added = root.find("added_tokens")) {
        for (const json::Value& a : added->items) {
            const json::Value* id = a.find("id");
            const json::Value* content = a.find("content");
            if (!id || !content) continue;
            const size_t k = std::stoul(id->text);
            if (k >= n) throw std::runtime_error("tokenizer.json: added token outside the vocabulary");
            t.pieces_[k] = content->text;
            if (!IsControl(content->text)) t.added_.push_back(static_cast<int>(k));
        }
    }
    t.to_id_.clear();
    for (size_t i = 0; i < n; ++i)
        if (!t.pieces_[i].empty()) t.to_id_[t.pieces_[i]] = static_cast<int>(i);

    for (const json::Value& m : merges->items) {
        std::string a, b;
        if (m.is_string()) {
            const size_t sp = m.text.find(' ');
            if (sp == std::string::npos) throw std::runtime_error("tokenizer.json: bad merge " + m.text);
            a = m.text.substr(0, sp);
            b = m.text.substr(sp + 1);
        } else if (m.is_array() && m.items.size() == 2) {
            a = m.items[0].text;
            b = m.items[1].text;
        } else {
            throw std::runtime_error("tokenizer.json: bad merge entry");
        }
        const int ia = t.id_of(a), ib = t.id_of(b), ic = t.id_of(a + b);
        if (ia < 0 || ib < 0 || ic < 0) throw std::runtime_error("tokenizer.json: merge \"" + a + " " + b + "\" uses unknown tokens");
        t.merges_.push_back({ia, ib, ic});
    }
    if (const json::Value* unk = model->find("unk_token"))
        if (unk->is_string()) t.unk_ = t.id_of(unk->text);
    t.build_index();
    return t;
}

void SpBpeTokenizer::build_index() {
    to_id_.clear();
    char_id_.clear();
    for (size_t i = 0; i < pieces_.size(); ++i) {
        const std::string& p = pieces_[i];
        if (p.empty()) continue;
        to_id_.emplace(p, static_cast<int>(i));
        if (IsControl(p)) continue;
        const std::vector<uint32_t> cps = utf8_decode(p);
        if (cps.size() == 1) char_id_.emplace(cps[0], static_cast<int>(i));
    }
    rank_.clear();
    for (size_t k = 0; k < merges_.size(); ++k)
        rank_.emplace(Key(static_cast<uint32_t>(merges_[k].a), static_cast<uint32_t>(merges_[k].b)), static_cast<int>(k));
    max_added_len_ = 0;
    added_by_byte_.assign(256, std::vector<int>());
    for (int id : added_) {
        const std::string& p = pieces_[static_cast<size_t>(id)];
        max_added_len_ = std::max(max_added_len_, p.size());
        if (!p.empty()) added_by_byte_[static_cast<unsigned char>(p[0])].push_back(id);
    }
    cache_.clear();
}

int SpBpeTokenizer::id_of(const std::string& piece) const {
    auto it = to_id_.find(piece);
    return it == to_id_.end() ? -1 : it->second;
}

void SpBpeTokenizer::encode_word(const std::vector<uint32_t>& word, bool skip_unknown, std::vector<int>& out) const {
    const std::string key = utf8_encode(word) + (skip_unknown && unk_ < 0 ? "\x01" : "");
    auto hit = cache_.find(key);
    if (hit != cache_.end()) {
        out.insert(out.end(), hit->second.begin(), hit->second.end());
        return;
    }
    std::vector<int> seq;
    seq.reserve(word.size());
    for (uint32_t cp : word) {
        auto it = char_id_.find(cp);
        if (it != char_id_.end()) {
            seq.push_back(it->second);
        } else if (unk_ >= 0) {
            seq.push_back(unk_);  // the vocabulary has <unk>: nothing to skip
        } else if (!skip_unknown) {
            throw std::invalid_argument("SpBpeTokenizer: character U+" + std::to_string(cp) + " is not in the vocabulary");
        }
    }
    while (seq.size() > 1) {
        int best = std::numeric_limits<int>::max();
        for (size_t i = 0; i + 1 < seq.size(); ++i) {
            auto it = rank_.find(Key(static_cast<uint32_t>(seq[i]), static_cast<uint32_t>(seq[i + 1])));
            if (it != rank_.end() && it->second < best) best = it->second;
        }
        if (best == std::numeric_limits<int>::max()) break;
        const Merge& m = merges_[static_cast<size_t>(best)];
        std::vector<int> next;
        next.reserve(seq.size());
        for (size_t i = 0; i < seq.size(); ++i) {
            if (i + 1 < seq.size() && seq[i] == m.a && seq[i + 1] == m.b) {
                next.push_back(m.result);
                ++i;
            } else {
                next.push_back(seq[i]);
            }
        }
        seq.swap(next);
    }
    if (cache_.size() > 200000) cache_.clear();
    cache_.emplace(key, seq);
    out.insert(out.end(), seq.begin(), seq.end());
}

void SpBpeTokenizer::encode_piece(const std::string& text, bool skip_unknown, std::vector<int>& out) const {
    std::vector<uint32_t> cps = utf8_decode(nfkc_ ? nfkc(text) : text);
    if (cps.empty()) return;
    for (uint32_t& c : cps)
        if (c == ' ') c = kMeta;
    if (cps[0] != kMeta) cps.insert(cps.begin(), kMeta);
    size_t start = 0;
    for (size_t i = 1; i <= cps.size(); ++i) {
        if (i == cps.size() || cps[i] == kMeta) {
            encode_word(std::vector<uint32_t>(cps.begin() + static_cast<std::ptrdiff_t>(start),
                                              cps.begin() + static_cast<std::ptrdiff_t>(i)),
                        skip_unknown, out);
            start = i;
        }
    }
}

std::vector<int> SpBpeTokenizer::encode(const std::string& text, bool skip_unknown) const {
    std::vector<int> out;
    size_t start = 0, i = 0;
    while (i < text.size()) {
        int match = -1;
        size_t len = 0;
        if (max_added_len_ > 0) {
            for (int id : added_by_byte_[static_cast<unsigned char>(text[i])]) {
                const std::string& p = pieces_[static_cast<size_t>(id)];
                if (p.size() > len && text.compare(i, p.size(), p) == 0) {
                    match = id;
                    len = p.size();
                }
            }
        }
        if (match < 0) {
            ++i;
            continue;
        }
        encode_piece(text.substr(start, i - start), skip_unknown, out);
        out.push_back(match);
        i += len;
        start = i;
    }
    encode_piece(text.substr(start), skip_unknown, out);
    return out;
}

std::string SpBpeTokenizer::token_text(int id) const {
    if (id < 0 || id >= vocab_size()) return std::string();
    std::string s = pieces_[static_cast<size_t>(id)];
    const std::string meta = Utf8(kMeta);
    for (size_t p = s.find(meta); p != std::string::npos; p = s.find(meta, p + 1)) s.replace(p, meta.size(), " ");
    return s;
}

std::string SpBpeTokenizer::decode(const std::vector<int>& ids) const {
    std::string s;
    for (int id : ids) s += token_text(id);
    if (!s.empty() && s[0] == ' ') s.erase(0, 1);
    return s;
}

// Format: u32 n, n strings; u32 merges, (a, b, result) each; u32 added, ids;
// i32 unk; u32 nfkc flag.
void SpBpeTokenizer::save(std::ostream& out) const {
    io::write_u32(out, static_cast<uint32_t>(pieces_.size()));
    for (const std::string& p : pieces_) io::write_string(out, p);
    io::write_u32(out, static_cast<uint32_t>(merges_.size()));
    for (const Merge& m : merges_) {
        io::write_u32(out, static_cast<uint32_t>(m.a));
        io::write_u32(out, static_cast<uint32_t>(m.b));
        io::write_u32(out, static_cast<uint32_t>(m.result));
    }
    io::write_u32(out, static_cast<uint32_t>(added_.size()));
    for (int id : added_) io::write_u32(out, static_cast<uint32_t>(id));
    io::write_u32(out, static_cast<uint32_t>(unk_));
    io::write_u32(out, nfkc_ ? 1u : 0u);
}

SpBpeTokenizer SpBpeTokenizer::load(std::istream& in) {
    SpBpeTokenizer t;
    const uint32_t n = io::read_u32(in);
    if (n == 0 || n > (1u << 24)) throw std::runtime_error("spbpe tokenizer: bad vocabulary size");
    t.pieces_.resize(n);
    for (uint32_t i = 0; i < n; ++i) t.pieces_[i] = io::read_string(in);
    const uint32_t nm = io::read_u32(in);
    t.merges_.resize(nm);
    for (Merge& m : t.merges_) {
        m.a = static_cast<int>(io::read_u32(in));
        m.b = static_cast<int>(io::read_u32(in));
        m.result = static_cast<int>(io::read_u32(in));
        if (m.a < 0 || m.b < 0 || m.result < 0 || static_cast<uint32_t>(std::max({m.a, m.b, m.result})) >= n)
            throw std::runtime_error("spbpe tokenizer: bad merge");
    }
    const uint32_t na = io::read_u32(in);
    t.added_.resize(na);
    for (int& id : t.added_) {
        id = static_cast<int>(io::read_u32(in));
        if (id < 0 || static_cast<uint32_t>(id) >= n) throw std::runtime_error("spbpe tokenizer: bad added token");
    }
    t.unk_ = static_cast<int>(io::read_u32(in));
    t.nfkc_ = io::read_u32(in) != 0;
    t.build_index();
    return t;
}

}  // namespace nn
