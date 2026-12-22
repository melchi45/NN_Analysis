// Character-level BPE with "▁" word markers, as Hugging Face tokenizers
// writes it for KoGPT2 (skt/kogpt2-base-v2) and other SentencePiece-style
// vocabularies: a tokenizer.json with a "BPE" model, an NFKC normalizer and a
// Metaspace pre-tokenizer.
//
// Encoding, in the order of the tokenizers library:
//   1. Added tokens that are not control tokens (KoGPT2: emoticons such as
//      ":-)" and emoji) are matched first in the raw text, leftmost-longest;
//      the text between them is encoded on its own. Control tokens such as
//      <usr> or </s> are never matched, so typed text cannot produce them.
//   2. NFKC normalization of each piece (nfkc() below).
//   3. Metaspace: every space becomes "▁", a "▁" is put in front when the
//      piece does not start with one, and the piece is split before every
//      "▁" ("▁▁두" -> "▁", "▁두"). Newlines stay inside the words.
//   4. Each word starts as its characters (a character outside the
//      vocabulary becomes <unk>) and the adjacent pair with the lowest merge
//      rank is merged until no pair has a merge.
// Decoding writes "▁" as a space and drops the space the encoder put in
// front of the text.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "nn/data/tokenizer.h"

namespace nn {

// NFKC normalization: each code point is replaced by its NFKC form, then
// adjacent characters are composed (Hangul jamo by formula, other scripts by
// the canonical pairs of Unicode). Canonical reordering of several combining
// marks is not done; text where that matters is rare and is checked against
// the reference in chapter 6.25.
std::string nfkc(const std::string& text);

class SpBpeTokenizer : public Tokenizer {
public:
    // From the contents of a Hugging Face tokenizer.json (BPE model,
    // Metaspace pre-tokenizer). Throws if the file uses other parts.
    static SpBpeTokenizer from_hf_json(const std::string& json_text);

    std::string kind() const override { return "spbpe"; }
    int vocab_size() const override { return static_cast<int>(pieces_.size()); }
    // Characters outside the vocabulary become <unk> (skip_unknown only
    // matters for a vocabulary without <unk>, where it drops them).
    std::vector<int> encode(const std::string& text, bool skip_unknown = false) const override;
    std::string decode(const std::vector<int>& ids) const override;
    std::string token_text(int id) const override;
    void save(std::ostream& out) const override;
    static SpBpeTokenizer load(std::istream& in);

    int id_of(const std::string& piece) const;  // -1 if not a token
    int unk_id() const { return unk_; }
    int num_merges() const { return static_cast<int>(merges_.size()); }
    int num_added() const { return static_cast<int>(added_.size()); }
    const std::string& piece(int id) const { return pieces_[static_cast<size_t>(id)]; }

private:
    struct Merge {
        int a, b, result;
    };
    void build_index();
    void encode_piece(const std::string& text, bool skip_unknown, std::vector<int>& out) const;
    void encode_word(const std::vector<uint32_t>& word, bool skip_unknown, std::vector<int>& out) const;

    std::vector<std::string> pieces_;  // token strings, "▁" for a space
    std::vector<Merge> merges_;        // in rank order
    std::vector<int> added_;           // added tokens matched in the text (not control tokens)
    int unk_ = -1;
    bool nfkc_ = false;

    std::unordered_map<std::string, int> to_id_;
    std::unordered_map<uint64_t, int> rank_;  // (a, b) -> index into merges_
    std::unordered_map<uint32_t, int> char_id_;
    size_t max_added_len_ = 0;
    std::vector<std::vector<int>> added_by_byte_;  // first byte -> added tokens
    mutable std::unordered_map<std::string, std::vector<int>> cache_;  // word -> ids
};

}  // namespace nn
