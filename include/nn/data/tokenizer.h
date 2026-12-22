// Tokenizers: text <-> token ids.
//
// Tokenizer is the common interface. Two implementations:
//   CharTokenizer  one token per Unicode code point (this file)
//   BpeTokenizer   byte-pair-encoding merges on top of the characters
//                  (bpe_tokenizer.h)
//
// The text is decoded from UTF-8 into Unicode code points, so Korean, English
// and symbols are all single characters.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nn {

std::vector<uint32_t> utf8_decode(const std::string& s);  // invalid bytes -> U+FFFD
std::string utf8_encode(const std::vector<uint32_t>& cps);

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    virtual std::string kind() const = 0;  // "char" | "bpe" (stored in checkpoints)
    virtual int vocab_size() const = 0;
    // Unknown characters are skipped (with skip_unknown) or throw.
    virtual std::vector<int> encode(const std::string& text, bool skip_unknown = false) const = 0;
    virtual std::string decode(const std::vector<int>& ids) const = 0;
    // The text one token stands for inside a longer text. decode({id}) may
    // differ at the start of a text (SpBpeTokenizer drops a leading space).
    virtual std::string token_text(int id) const { return decode({id}); }
    virtual void save(std::ostream& out) const = 0;
};

// Reads a tokenizer of the given kind written by Tokenizer::save.
std::unique_ptr<Tokenizer> load_tokenizer(const std::string& kind, std::istream& in);

class CharTokenizer : public Tokenizer {
public:
    CharTokenizer() = default;
    static CharTokenizer build(const std::string& text);

    std::string kind() const override { return "char"; }
    int vocab_size() const override { return static_cast<int>(chars_.size()); }
    std::vector<int> encode(const std::string& text, bool skip_unknown = false) const override;
    std::string decode(const std::vector<int>& ids) const override;
    int id_of(uint32_t cp) const;  // -1 if unknown
    const std::vector<uint32_t>& chars() const { return chars_; }

    void save(std::ostream& out) const override;
    static CharTokenizer load(std::istream& in);

private:
    void index();
    std::vector<uint32_t> chars_;
    std::unordered_map<uint32_t, int> to_id_;
};

std::string read_text_file(const std::string& path);

}  // namespace nn
