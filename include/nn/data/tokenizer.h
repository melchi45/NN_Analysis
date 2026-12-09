// Character-level tokenizer.
//
// The text is decoded from UTF-8 into Unicode code points, so Korean, English
// and symbols are all single tokens. The vocabulary is the sorted set of code
// points that occur in the training text.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <unordered_map>
#include <vector>

namespace nn {

std::vector<uint32_t> utf8_decode(const std::string& s);  // invalid bytes -> U+FFFD
std::string utf8_encode(const std::vector<uint32_t>& cps);

class CharTokenizer {
public:
    CharTokenizer() = default;
    static CharTokenizer build(const std::string& text);

    int vocab_size() const { return static_cast<int>(chars_.size()); }
    // Unknown characters are skipped (with skip_unknown) or throw.
    std::vector<int> encode(const std::string& text, bool skip_unknown = false) const;
    std::string decode(const std::vector<int>& ids) const;
    int id_of(uint32_t cp) const;  // -1 if unknown
    const std::vector<uint32_t>& chars() const { return chars_; }

    void save(std::ostream& out) const;
    static CharTokenizer load(std::istream& in);

private:
    void index();
    std::vector<uint32_t> chars_;
    std::unordered_map<uint32_t, int> to_id_;
};

std::string read_text_file(const std::string& path);

}  // namespace nn
