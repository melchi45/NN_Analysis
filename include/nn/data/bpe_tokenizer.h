// Byte-pair encoding over characters (Sennrich et al., 2016).
//
// Training starts from the character vocabulary and repeatedly merges the
// most frequent adjacent pair of tokens into a new token, until the target
// vocabulary size is reached (or no pair occurs twice). Encoding applies the
// learned merges in the order they were learned; decoding concatenates the
// strings of the tokens.
//
// Simplifications compared with GPT-2's tokenizer: the base symbols are
// characters (code points) of the training text instead of bytes, and there
// is no pre-splitting into words, so merges may span spaces.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "nn/data/tokenizer.h"

namespace nn {

class BpeTokenizer : public Tokenizer {
public:
    // vocab_size includes the base characters; it must not exceed 8192.
    static BpeTokenizer train(const std::string& text, int vocab_size);

    std::string kind() const override { return "bpe"; }
    int vocab_size() const override { return static_cast<int>(pieces_.size()); }
    std::vector<int> encode(const std::string& text, bool skip_unknown = false) const override;
    std::string decode(const std::vector<int>& ids) const override;
    void save(std::ostream& out) const override;
    static BpeTokenizer load(std::istream& in);

    int num_merges() const { return static_cast<int>(merges_.size()); }
    const std::string& piece(int id) const { return pieces_[static_cast<size_t>(id)]; }

private:
    void build_pieces();
    // Applies merge k (new id = base + k) to a token sequence in place.
    static void apply_merge(std::vector<int>& seq, int a, int b, int new_id);

    CharTokenizer base_;
    std::vector<std::pair<int, int>> merges_;  // merge k creates id base_size + k
    std::vector<std::string> pieces_;          // UTF-8 string of every token
};

// "char", "bpe" or "bytebpe" (with the target vocabulary size) built from text.
std::unique_ptr<Tokenizer> build_tokenizer(const std::string& kind, const std::string& text, int bpe_vocab);

// Average number of characters (code points) per token for this text: used
// to convert a loss per token into a loss per character, so models with
// different tokenizers can be compared.
double chars_per_token(const Tokenizer& tok, const std::string& text);

}  // namespace nn
