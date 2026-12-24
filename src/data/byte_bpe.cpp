#include "nn/data/byte_bpe.h"

#include <algorithm>
#include <istream>
#include <map>
#include <utility>
#include <ostream>
#include <queue>
#include <stdexcept>
#include <unordered_set>

#include "nn/data/json.h"
#include "nn/ops.h"
#include "nn/serialize.h"

namespace nn {

namespace {

struct CodeRange {
    uint32_t lo, hi;
};

#include "unicode_classes.inc"

template <size_t N>
bool InRanges(const CodeRange (&r)[N], uint32_t cp) {
    // First range whose upper end is >= cp.
    const CodeRange* it = std::lower_bound(r, r + N, cp, [](const CodeRange& c, uint32_t v) { return c.hi < v; });
    return it != r + N && it->lo <= cp;
}

enum Class { kLetter, kNumber, kSpace, kOther };

// One decoded character: its class, its code point and where its bytes are.
struct Sym {
    Class cls;
    uint32_t cp;
    size_t pos, len;
};

// Decodes UTF-8 without replacing anything: an invalid byte becomes a
// one-byte symbol of class kOther, so the chunks still cover every byte.
std::vector<Sym> Decode(const std::string& s, size_t from, size_t to) {
    std::vector<Sym> out;
    out.reserve(to - from);
    const auto* b = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = to;
    for (size_t i = from; i < n;) {
        uint32_t cp = b[i];
        size_t len = 1;
        if (cp >= 0x80) {
            size_t need = 0;
            uint32_t min = 0;
            if ((cp & 0xE0) == 0xC0) need = 1, cp &= 0x1F, min = 0x80;
            else if ((cp & 0xF0) == 0xE0) need = 2, cp &= 0x0F, min = 0x800;
            else if ((cp & 0xF8) == 0xF0) need = 3, cp &= 0x07, min = 0x10000;
            bool ok = need > 0;
            if (ok) {
                for (size_t k = 1; k <= need; ++k) {
                    if (i + k >= n || (b[i + k] & 0xC0) != 0x80) {
                        ok = false;
                        break;
                    }
                    cp = (cp << 6) | (b[i + k] & 0x3F);
                }
            }
            ok = ok && cp >= min && cp <= 0x10FFFF && !(cp >= 0xD800 && cp <= 0xDFFF);
            if (ok) {
                len = need + 1;
            } else {
                out.push_back({kOther, 0xFFFD, i, 1});
                ++i;
                continue;
            }
        }
        Class c = kOther;
        if (InRanges(kLetterRanges, cp)) c = kLetter;
        else if (InRanges(kNumberRanges, cp)) c = kNumber;
        else if (InRanges(kSpaceRanges, cp)) c = kSpace;
        out.push_back({c, cp, i, len});
        i += len;
    }
    return out;
}

uint64_t Key(int a, int b) { return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b); }

// Merges every non-overlapping (a, b) of seq, left to right, into id.
void MergePair(std::vector<int>& seq, int a, int b, int id) {
    size_t w = 0;
    for (size_t r = 0; r < seq.size(); ++r) {
        if (r + 1 < seq.size() && seq[r] == a && seq[r + 1] == b) {
            seq[w++] = id;
            ++r;
        } else {
            seq[w++] = seq[r];
        }
    }
    seq.resize(w);
}

std::vector<int> Bytes(const std::string& s) {
    std::vector<int> ids(s.size());
    for (size_t i = 0; i < s.size(); ++i) ids[i] = static_cast<unsigned char>(s[i]);
    return ids;
}

// GPT-2's pattern on the bytes [from, to) of text: calls emit(pos, len) for
// each chunk in order.
template <class F>
void SplitRange(const std::string& text, size_t from, size_t to, F&& emit_chunk) {
    const std::vector<Sym> sy = Decode(text, from, to);
    const size_t n = sy.size();
    auto emit = [&](size_t i, size_t j) {  // symbols [i, j)
        const size_t a = sy[i].pos, z = sy[j - 1].pos + sy[j - 1].len;
        emit_chunk(a, z - a);
    };
    auto is = [&](size_t k, Class c) { return k < n && sy[k].cls == c; };
    auto cp = [&](size_t k) { return k < n ? sy[k].cp : 0u; };
    size_t i = 0;
    while (i < n) {
        // 's 't 're 've 'm 'll 'd
        if (cp(i) == '\'') {
            const uint32_t c1 = cp(i + 1), c2 = cp(i + 2);
            size_t len = 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') len = 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) len = 3;
            if (len) {
                emit(i, i + len);
                i += len;
                continue;
            }
        }
        // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`
        const size_t s = cp(i) == ' ' ? i + 1 : i;
        if (s < n && sy[s].cls != kSpace) {
            const Class c = sy[s].cls;
            size_t j = s + 1;
            while (is(j, c)) ++j;
            emit(i, j);
            i = j;
            continue;
        }
        // `\s+(?!\S)` then `\s+`: a run of white space; when a non-space
        // follows, its last character is left to start the next chunk.
        size_t j = i;
        while (is(j, kSpace)) ++j;
        if (j > i + 1 && j < n) --j;
        emit(i, j);
        i = j;
    }
}

bool PlainAscii(unsigned char c) { return c > 0x20 && c < 0x7F; }

}  // namespace

std::vector<size_t> gpt2_segments(const std::string& text, size_t target) {
    std::vector<size_t> cut{0};
    const size_t n = text.size();
    if (target < 1) target = 1;
    size_t p = target;
    while (p < n) {
        // A newline between two printable ASCII characters ("end.\nOnce"):
        // the newline is a chunk of its own, and nothing before or after
        // looks across it, so the pattern splits both sides the same way
        // whether or not the text is cut there.
        while (p < n && !(p >= 2 && text[p - 1] == '\n' && PlainAscii(static_cast<unsigned char>(text[p - 2])) &&
                          PlainAscii(static_cast<unsigned char>(text[p]))))
            ++p;
        if (p >= n) break;
        cut.push_back(p);
        p += target;
    }
    cut.push_back(n);
    return cut;
}

std::vector<std::string> gpt2_split(const std::string& text) {
    std::vector<std::string> chunks;
    const std::vector<size_t> cut = gpt2_segments(text);
    for (size_t k = 0; k + 1 < cut.size(); ++k)
        SplitRange(text, cut[k], cut[k + 1], [&](size_t a, size_t len) { chunks.push_back(text.substr(a, len)); });
    return chunks;
}

namespace {

// Segments grouped into about 8 pieces of work per thread, so a group
// amortizes its own cache or counts while the threads stay balanced.
std::vector<size_t> Groups(const std::vector<size_t>& cut) {
    const size_t segs = cut.size() - 1;
    const size_t want = static_cast<size_t>(std::max(1, ops::num_threads())) * 8;
    const size_t per = std::max<size_t>(1, (segs + want - 1) / want);
    std::vector<size_t> g;
    for (size_t k = 0; k < segs; k += per) g.push_back(k);
    g.push_back(segs);
    return g;
}

}  // namespace

size_t utf8_char_starts(const std::string& bytes) {
    size_t n = 0;
    for (char c : bytes)
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) ++n;
    return n;
}

ByteBpeTokenizer ByteBpeTokenizer::train(const std::string& text, int vocab_size) {
    if (vocab_size < kBase || vocab_size > kMaxVocab)
        throw std::invalid_argument("ByteBpeTokenizer: vocab_size must be in [256, 65536]");

    // Distinct chunks with their frequencies, in byte order (deterministic).
    // Large texts are counted in segments on all threads; the counts are sums,
    // so the result does not depend on the threads.
    using Counts = std::unordered_map<std::string, long long>;
    const std::vector<size_t> cut = gpt2_segments(text);
    const std::vector<size_t> grp = Groups(cut);
    const int ng = static_cast<int>(grp.size()) - 1;
    std::vector<Counts> part(static_cast<size_t>(ng));
#pragma omp parallel for schedule(dynamic) if (text.size() >= (size_t(1) << 22))
    for (int g = 0; g < ng; ++g) {
        Counts& c = part[static_cast<size_t>(g)];
        for (size_t k = grp[static_cast<size_t>(g)]; k < grp[static_cast<size_t>(g) + 1]; ++k)
            SplitRange(text, cut[k], cut[k + 1], [&](size_t a, size_t len) { ++c[text.substr(a, len)]; });
    }
    Counts all;
    for (Counts& c : part) {
        if (all.empty()) {
            all.swap(c);
            continue;
        }
        for (auto& kv : c) all[kv.first] += kv.second;
        Counts().swap(c);
    }
    std::vector<std::pair<std::string, long long>> freq_of(all.begin(), all.end());
    Counts().swap(all);
    std::sort(freq_of.begin(), freq_of.end());
    std::vector<std::vector<int>> words;
    std::vector<long long> freq;
    words.reserve(freq_of.size());
    freq.reserve(freq_of.size());
    for (const auto& kv : freq_of) {
        words.push_back(Bytes(kv.first));
        freq.push_back(kv.second);
    }

    // Pair counts (weighted by chunk frequency) and the chunks a pair may be in.
    std::unordered_map<uint64_t, long long> count;
    std::unordered_map<uint64_t, std::vector<int>> where;
    for (size_t w = 0; w < words.size(); ++w) {
        const std::vector<int>& s = words[w];
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            const uint64_t k = Key(s[i], s[i + 1]);
            count[k] += freq[w];
            std::vector<int>& v = where[k];
            if (v.empty() || v.back() != static_cast<int>(w)) v.push_back(static_cast<int>(w));
        }
    }
    // Max-heap on (count, smallest pair): ties go to the smallest (a, b), as
    // in BpeTokenizer. Entries go stale when a count changes; they are
    // skipped when popped.
    using Entry = std::pair<long long, uint64_t>;
    auto worse = [](const Entry& x, const Entry& y) {
        return x.first != y.first ? x.first < y.first : x.second > y.second;
    };
    std::priority_queue<Entry, std::vector<Entry>, decltype(worse)> heap(worse);
    for (const auto& kv : count) heap.push({kv.second, kv.first});

    ByteBpeTokenizer t;
    std::vector<int> stamp(words.size(), -1);
    for (int id = kBase; id < vocab_size; ++id) {
        Entry top{0, 0};
        bool found = false;
        while (!heap.empty()) {
            top = heap.top();
            heap.pop();
            auto it = count.find(top.second);
            if (it != count.end() && it->second == top.first) {
                found = true;
                break;
            }
        }
        if (!found || top.first < 2) break;  // nothing worth merging
        const int a = static_cast<int>(top.second >> 32), b = static_cast<int>(top.second & 0xFFFFFFFFu);
        t.merges_.emplace_back(a, b);

        std::unordered_set<uint64_t> changed;
        std::vector<int> users;
        users.swap(where[top.second]);
        for (int w : users) {
            if (stamp[static_cast<size_t>(w)] == id) continue;  // listed twice
            stamp[static_cast<size_t>(w)] = id;
            std::vector<int>& s = words[static_cast<size_t>(w)];
            const long long f = freq[static_cast<size_t>(w)];
            bool has = false;
            for (size_t i = 0; i + 1 < s.size() && !has; ++i) has = s[i] == a && s[i + 1] == b;
            if (!has) continue;  // stale entry: the pair was merged away earlier
            for (size_t i = 0; i + 1 < s.size(); ++i) {
                const uint64_t k = Key(s[i], s[i + 1]);
                count[k] -= f;
                changed.insert(k);
            }
            MergePair(s, a, b, id);
            for (size_t i = 0; i + 1 < s.size(); ++i) {
                const uint64_t k = Key(s[i], s[i + 1]);
                count[k] += f;
                changed.insert(k);
                if (s[i] == id || s[i + 1] == id) {
                    std::vector<int>& v = where[k];
                    if (v.empty() || v.back() != w) v.push_back(w);
                }
            }
        }
        count.erase(top.second);
        where.erase(top.second);
        // Sorted, so the heap is built in the same order on every platform.
        std::vector<uint64_t> keys(changed.begin(), changed.end());
        std::sort(keys.begin(), keys.end());
        for (uint64_t k : keys) {
            auto it = count.find(k);
            if (it == count.end()) continue;
            if (it->second <= 0) {
                count.erase(it);
                continue;
            }
            heap.push({it->second, k});
        }
    }
    t.build_index();
    return t;
}

void ByteBpeTokenizer::build_index() {
    pieces_.clear();
    rank_.clear();
    cache_.clear();
    pieces_.assign(kBase, std::string());
    for (int i = 0; i < kBase; ++i)
        pieces_[static_cast<size_t>(byte_id(static_cast<unsigned char>(i)))] = std::string(1, static_cast<char>(i));
    for (size_t k = 0; k < merges_.size(); ++k) {
        const auto& m = merges_[k];
        pieces_.push_back(pieces_[static_cast<size_t>(m.first)] + pieces_[static_cast<size_t>(m.second)]);
        rank_[Key(m.first, m.second)] = static_cast<int>(k);
    }
    for (const std::string& sp : specials_) pieces_.push_back(sp);
}

std::vector<int> ByteBpeTokenizer::encode_chunk(const std::string& chunk, ChunkCache& cache) const {
    auto hit = cache.find(chunk);
    if (hit != cache.end()) return hit->second;
    std::vector<int> s = Bytes(chunk);
    if (!byte_ids_.empty())
        for (int& x : s) x = byte_ids_[static_cast<size_t>(x)];
    // Merge the pair learned first, until no adjacent pair has a merge.
    while (s.size() > 1) {
        int best = -1;
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            auto it = rank_.find(Key(s[i], s[i + 1]));
            if (it != rank_.end() && (best < 0 || it->second < best)) best = it->second;
        }
        if (best < 0) break;
        const auto& m = merges_[static_cast<size_t>(best)];
        MergePair(s, m.first, m.second, kBase + best);
    }
    if (cache.size() >= 100000) cache.clear();  // bound the memory on large texts
    cache.emplace(chunk, s);
    return s;
}

std::vector<int> ByteBpeTokenizer::encode(const std::string& text, bool) const {
    const std::vector<size_t> cut = gpt2_segments(text);
    if (text.size() < (size_t(1) << 22)) {  // small: one pass with the tokenizer's own cache
        std::vector<int> ids;
        for (size_t k = 0; k + 1 < cut.size(); ++k)
            SplitRange(text, cut[k], cut[k + 1], [&](size_t a, size_t len) {
                const std::vector<int> part = encode_chunk(text.substr(a, len), cache_);
                ids.insert(ids.end(), part.begin(), part.end());
            });
        return ids;
    }
    // Large: groups of segments on all threads, each with a cache of its own,
    // joined in order. Each chunk is encoded the same way wherever it is, so
    // the ids equal those of the single pass.
    const std::vector<size_t> grp = Groups(cut);
    const int ng = static_cast<int>(grp.size()) - 1;
    std::vector<std::vector<int>> part(static_cast<size_t>(ng));
#pragma omp parallel for schedule(dynamic)
    for (int g = 0; g < ng; ++g) {
        ChunkCache cache;
        std::vector<int>& out = part[static_cast<size_t>(g)];
        out.reserve((cut[grp[static_cast<size_t>(g) + 1]] - cut[grp[static_cast<size_t>(g)]]) / 3);
        for (size_t k = grp[static_cast<size_t>(g)]; k < grp[static_cast<size_t>(g) + 1]; ++k)
            SplitRange(text, cut[k], cut[k + 1], [&](size_t a, size_t len) {
                const std::vector<int> ids = encode_chunk(text.substr(a, len), cache);
                out.insert(out.end(), ids.begin(), ids.end());
            });
    }
    size_t total = 0;
    for (const auto& v : part) total += v.size();
    std::vector<int> ids;
    ids.reserve(total);
    for (auto& v : part) {
        ids.insert(ids.end(), v.begin(), v.end());
        std::vector<int>().swap(v);
    }
    return ids;
}

std::string ByteBpeTokenizer::decode(const std::vector<int>& ids) const {
    std::string s;
    for (int id : ids)
        if (id >= 0 && id < vocab_size()) s += pieces_[static_cast<size_t>(id)];
    return s;
}

// Format 1: u32 version (1), u32 pre-split pattern (1 = GPT-2), u32 merges,
// then (i32 a, i32 b) per merge. Format 2 (GPT-2's vocabulary) adds
// u32 has_byte_map, 256 x i32 byte ids if 1, u32 specials, specials x string.
void ByteBpeTokenizer::save(std::ostream& out) const {
    const bool v2 = !byte_ids_.empty() || !specials_.empty();
    io::write_u32(out, v2 ? 2 : 1);
    io::write_u32(out, 1);
    io::write_u32(out, static_cast<uint32_t>(merges_.size()));
    for (const auto& m : merges_) {
        io::write_i32(out, m.first);
        io::write_i32(out, m.second);
    }
    if (!v2) return;
    io::write_u32(out, byte_ids_.empty() ? 0 : 1);
    for (int id : byte_ids_) io::write_i32(out, id);
    io::write_u32(out, static_cast<uint32_t>(specials_.size()));
    for (const std::string& sp : specials_) io::write_string(out, sp);
}

ByteBpeTokenizer ByteBpeTokenizer::load(std::istream& in) {
    const uint32_t version = io::read_u32(in);
    if (version != 1 && version != 2) throw std::runtime_error("bytebpe: unknown format version");
    if (io::read_u32(in) != 1) throw std::runtime_error("bytebpe: unknown pre-split pattern");
    const uint32_t n = io::read_u32(in);
    if (n > static_cast<uint32_t>(kMaxVocab - kBase)) throw std::runtime_error("bytebpe: too many merges");
    ByteBpeTokenizer t;
    for (uint32_t k = 0; k < n; ++k) {
        const int a = io::read_i32(in), b = io::read_i32(in);
        const int limit = kBase + static_cast<int>(k);
        if (a < 0 || b < 0 || a >= limit || b >= limit) throw std::runtime_error("bytebpe: corrupt merge table");
        t.merges_.emplace_back(a, b);
    }
    if (version == 2) {
        if (io::read_u32(in) == 1) {
            std::vector<bool> seen(kBase, false);
            for (int i = 0; i < kBase; ++i) {
                const int id = io::read_i32(in);
                if (id < 0 || id >= kBase || seen[static_cast<size_t>(id)])
                    throw std::runtime_error("bytebpe: corrupt byte map");
                seen[static_cast<size_t>(id)] = true;
                t.byte_ids_.push_back(id);
            }
        }
        const uint32_t ns = io::read_u32(in);
        if (ns > static_cast<uint32_t>(kMaxVocab - kBase) - n) throw std::runtime_error("bytebpe: too many special tokens");
        for (uint32_t i = 0; i < ns; ++i) t.specials_.push_back(io::read_string(in));
    }
    t.build_index();
    return t;
}

namespace {

// GPT-2 stores every token as printable characters: byte b is the character
// b itself for the printable bytes '!'..'~', 0xA1..0xAC, 0xAE..0xFF, and
// U+0100 + n for the n-th other byte (bytes_to_unicode() in GPT-2's
// encoder.py). So a space is "Ġ" ("Ġ").
std::string Gpt2TextToBytes(const std::string& s, const std::unordered_map<uint32_t, int>& byte_of) {
    std::string out;
    for (uint32_t cp : utf8_decode(s)) {
        auto it = byte_of.find(cp);
        if (it == byte_of.end()) throw std::runtime_error("gpt2 vocabulary: character outside GPT-2's byte table");
        out += static_cast<char>(it->second);
    }
    return out;
}

}  // namespace

ByteBpeTokenizer ByteBpeTokenizer::from_gpt2(const std::string& vocab_json, const std::string& merges_txt) {
    std::unordered_map<uint32_t, int> byte_of;
    int extra = 0;
    for (int b = 0; b < kBase; ++b) {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        byte_of[printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++)] = b;
    }

    // vocab.json: {"token": id, ...}; ids must be 0 .. size-1, each once.
    const json::Value v = json::parse(vocab_json);
    if (!v.is_object()) throw std::runtime_error("gpt2 vocab.json: not an object");
    const size_t n_tokens = v.members.size();
    if (n_tokens < static_cast<size_t>(kBase) || n_tokens > static_cast<size_t>(kMaxVocab))
        throw std::runtime_error("gpt2 vocab.json: vocabulary size out of range");
    std::vector<std::string> piece(n_tokens);
    std::vector<bool> seen(n_tokens, false);
    std::map<std::string, int> id_of;
    for (const auto& kv : v.members) {
        if (kv.second.type != json::Value::kNumber) throw std::runtime_error("gpt2 vocab.json: id is not a number");
        const long id = std::stol(kv.second.text);
        if (id < 0 || static_cast<size_t>(id) >= n_tokens || seen[static_cast<size_t>(id)])
            throw std::runtime_error("gpt2 vocab.json: ids are not 0 .. size-1");
        seen[static_cast<size_t>(id)] = true;
        piece[static_cast<size_t>(id)] = Gpt2TextToBytes(kv.first, byte_of);
        id_of[piece[static_cast<size_t>(id)]] = static_cast<int>(id);
    }

    ByteBpeTokenizer t;
    t.byte_ids_.resize(kBase);
    for (int b = 0; b < kBase; ++b) {
        auto it = id_of.find(std::string(1, static_cast<char>(b)));
        if (it == id_of.end() || it->second >= kBase) throw std::runtime_error("gpt2 vocab.json: a byte is not among ids 0-255");
        t.byte_ids_[static_cast<size_t>(b)] = it->second;
    }

    // merges.txt: "#version" line, then one "left right" pair per line.
    size_t pos = 0;
    while (pos < merges_txt.size()) {
        size_t end = merges_txt.find('\n', pos);
        if (end == std::string::npos) end = merges_txt.size();
        std::string line = merges_txt.substr(pos, end - pos);
        pos = end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.compare(0, 8, "#version") == 0) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos || line.find(' ', sp + 1) != std::string::npos)
            throw std::runtime_error("gpt2 merges.txt: malformed line: " + line);
        const std::string a = Gpt2TextToBytes(line.substr(0, sp), byte_of);
        const std::string b = Gpt2TextToBytes(line.substr(sp + 1), byte_of);
        auto ia = id_of.find(a), ib = id_of.find(b), iab = id_of.find(a + b);
        const int expect = kBase + static_cast<int>(t.merges_.size());
        if (ia == id_of.end() || ib == id_of.end() || iab == id_of.end() || iab->second != expect ||
            ia->second >= expect || ib->second >= expect)
            throw std::runtime_error("gpt2 merges.txt: merge " + std::to_string(t.merges_.size()) +
                                     " does not create token " + std::to_string(expect));
        t.merges_.emplace_back(ia->second, ib->second);
    }
    for (size_t id = kBase + t.merges_.size(); id < n_tokens; ++id) t.specials_.push_back(piece[id]);
    t.build_index();
    return t;
}

}  // namespace nn
