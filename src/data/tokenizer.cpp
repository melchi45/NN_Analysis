#include "nn/data/tokenizer.h"

#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "nn/serialize.h"

namespace nn {

std::vector<uint32_t> utf8_decode(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp;
        int extra;
        if (c < 0x80) {
            cp = c;
            extra = 0;
        } else if ((c >> 5) == 0x6) {
            cp = c & 0x1F;
            extra = 1;
        } else if ((c >> 4) == 0xE) {
            cp = c & 0x0F;
            extra = 2;
        } else if ((c >> 3) == 0x1E) {
            cp = c & 0x07;
            extra = 3;
        } else {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        if (i + static_cast<size_t>(extra) >= s.size()) {  // truncated sequence at the end
            out.push_back(0xFFFD);
            break;
        }
        bool ok = true;
        for (int k = 1; k <= extra; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
            if ((cc >> 6) != 0x2) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        out.push_back(cp);
        i += static_cast<size_t>(extra) + 1;
    }
    return out;
}

std::string utf8_encode(const std::vector<uint32_t>& cps) {
    std::string s;
    for (uint32_t cp : cps) {
        if (cp < 0x80) {
            s += static_cast<char>(cp);
        } else if (cp < 0x800) {
            s += static_cast<char>(0xC0 | (cp >> 6));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            s += static_cast<char>(0xE0 | (cp >> 12));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            s += static_cast<char>(0xF0 | (cp >> 18));
            s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    return s;
}

CharTokenizer CharTokenizer::build(const std::string& text) {
    std::vector<uint32_t> cps = utf8_decode(text);
    std::set<uint32_t> uniq(cps.begin(), cps.end());
    CharTokenizer t;
    t.chars_.assign(uniq.begin(), uniq.end());
    t.index();
    return t;
}

void CharTokenizer::index() {
    to_id_.clear();
    for (size_t i = 0; i < chars_.size(); ++i) to_id_[chars_[i]] = static_cast<int>(i);
}

int CharTokenizer::id_of(uint32_t cp) const {
    auto it = to_id_.find(cp);
    return it == to_id_.end() ? -1 : it->second;
}

std::vector<int> CharTokenizer::encode(const std::string& text, bool skip_unknown) const {
    std::vector<int> ids;
    for (uint32_t cp : utf8_decode(text)) {
        const int id = id_of(cp);
        if (id < 0) {
            if (skip_unknown) continue;
            throw std::invalid_argument("CharTokenizer: character U+" + std::to_string(cp) +
                                        " is not in the vocabulary");
        }
        ids.push_back(id);
    }
    return ids;
}

std::string CharTokenizer::decode(const std::vector<int>& ids) const {
    std::vector<uint32_t> cps;
    cps.reserve(ids.size());
    for (int id : ids) {
        if (id >= 0 && id < vocab_size()) cps.push_back(chars_[static_cast<size_t>(id)]);
    }
    return utf8_encode(cps);
}

void CharTokenizer::save(std::ostream& out) const {
    io::write_u32(out, static_cast<uint32_t>(chars_.size()));
    for (uint32_t c : chars_) io::write_u32(out, c);
}

CharTokenizer CharTokenizer::load(std::istream& in) {
    CharTokenizer t;
    const uint32_t n = io::read_u32(in);
    t.chars_.resize(n);
    for (uint32_t i = 0; i < n; ++i) t.chars_[i] = io::read_u32(in);
    t.index();
    return t;
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    // Sized read in pieces: MSVC's ostringstream stops at 2^31 - 1 bytes,
    // which cut a 2.2 GB corpus short.
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    if (size < 0) throw std::runtime_error("cannot read " + path);
    std::string s(static_cast<size_t>(size), '\0');
    const size_t piece = size_t(1) << 26;
    for (size_t at = 0; at < s.size();) {
        const size_t n = std::min(piece, s.size() - at);
        in.read(&s[at], static_cast<std::streamsize>(n));
        if (static_cast<size_t>(in.gcount()) != n) throw std::runtime_error("cannot read " + path);
        at += n;
    }
    // Normalize CRLF -> LF so Windows and Unix checkouts give the same tokens
    s.erase(std::remove(s.begin(), s.end(), '\r'), s.end());
    // Strip UTF-8 BOM
    if (s.size() >= 3 && s.compare(0, 3, "\xEF\xBB\xBF") == 0) s.erase(0, 3);
    return s;
}

}  // namespace nn
