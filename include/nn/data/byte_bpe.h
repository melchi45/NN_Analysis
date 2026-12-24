// Byte-level byte-pair encoding as in GPT-2 (Radford et al., 2019).
//
// The base vocabulary is the 256 byte values, so any UTF-8 text (Korean,
// emoji, binary noise) is encoded without unknown symbols. Before merging,
// the text is split into chunks by GPT-2's pattern
//
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// (a word with its leading space, a number, a run of punctuation, white
// space), and merges never cross a chunk boundary. Training counts the
// distinct chunks once with their frequency and updates the pair counts
// incrementally, so a merge costs time proportional to the chunks that
// contain the merged pair, not to the whole text.
//
// Encoding a chunk merges, again and again, the adjacent pair whose merge
// was learned first, as GPT-2's encoder does. A token may end in the middle
// of a multi-byte character; decode() of a whole sequence restores the text.
//
// from_gpt2() loads GPT-2's own vocabulary (vocab.json, merges.txt). Its
// 256 byte tokens are numbered in a different order (byte_id()), merge k
// still creates id 256 + k, and <|endoftext|> follows as a special token:
// it decodes to its text, but encode() treats that text as ordinary bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nn/data/tokenizer.h"

namespace nn {

// GPT-2 pre-splitting: the chunks of `text` in order; concatenated they
// give `text` back. A byte that is not valid UTF-8 counts as a symbol
// (neither letter, number nor space), like punctuation.
std::vector<std::string> gpt2_split(const std::string& text);

// Where gpt2_split may cut a long text into segments that split the same way
// on their own: 0, then about every `target` bytes the next position after a
// newline that stands between two printable ASCII characters, then the text
// size. Encoding and training run on these segments, so the whole text is
// never decoded at once and the segments can go to different threads.
std::vector<size_t> gpt2_segments(const std::string& text, size_t target = size_t(1) << 20);

class ByteBpeTokenizer : public Tokenizer {
public:
    static constexpr int kBase = 256;
    static constexpr int kMaxVocab = 65536;

    // vocab_size includes the 256 bytes; merges stop early when no pair
    // occurs at least twice.
    static ByteBpeTokenizer train(const std::string& text, int vocab_size);
    // GPT-2's tokenizer from the contents of vocab.json and merges.txt.
    static ByteBpeTokenizer from_gpt2(const std::string& vocab_json, const std::string& merges_txt);

    std::string kind() const override { return "bytebpe"; }
    int vocab_size() const override {
        return kBase + static_cast<int>(merges_.size() + specials_.size());
    }
    // Every byte is in the vocabulary: skip_unknown has nothing to skip.
    std::vector<int> encode(const std::string& text, bool skip_unknown = false) const override;
    std::string decode(const std::vector<int>& ids) const override;
    void save(std::ostream& out) const override;
    static ByteBpeTokenizer load(std::istream& in);

    int num_merges() const { return static_cast<int>(merges_.size()); }
    const std::pair<int, int>& merge(int k) const { return merges_[static_cast<size_t>(k)]; }
    const std::string& piece(int id) const { return pieces_[static_cast<size_t>(id)]; }
    // Token id of a single byte: the byte itself, except for GPT-2's vocabulary.
    int byte_id(unsigned char b) const { return byte_ids_.empty() ? b : byte_ids_[b]; }
    int num_specials() const { return static_cast<int>(specials_.size()); }

private:
    void build_index();
    using ChunkCache = std::unordered_map<std::string, std::vector<int>>;
    std::vector<int> encode_chunk(const std::string& chunk, ChunkCache& cache) const;

    std::vector<std::pair<int, int>> merges_;      // merge k creates id 256 + k
    std::vector<int> byte_ids_;                    // byte -> id; empty: the identity
    std::vector<std::string> specials_;            // ids after the merges
    std::vector<std::string> pieces_;              // bytes of every token
    std::unordered_map<uint64_t, int> rank_;       // pair (a, b) -> merge index
    mutable ChunkCache cache_;                     // chunk -> ids (encode of small texts)
};

// Number of characters a piece of bytes stands for: the bytes that start a
// UTF-8 character (all but the continuation bytes 10xxxxxx). Summed over the
// tokens of a text it gives the characters of the text, also when a token
// ends inside a character.
size_t utf8_char_starts(const std::string& bytes);

}  // namespace nn
