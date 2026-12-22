// Convert OpenAI's GPT-2 (Hugging Face files) into a MiniGPT checkpoint that
// lm_generate and lm_eval can use.
//
//   gpt2_import --dir external/gpt2 --out gpt2.ckpt
//
// --dir holds model.safetensors, vocab.json and merges.txt from
// https://huggingface.co/openai-community/gpt2 (or gpt2-medium, -large, -xl).
// A directory with tokenizer.json instead of vocab.json is a GPT-2 model with
// a "▁" character BPE vocabulary, such as KoGPT2 (skt/kogpt2-base-v2); its
// model.safetensors is written by tools/kogpt2_to_safetensors.py.

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>

#include "nn/args.h"
#include "nn/data/byte_bpe.h"
#include "nn/data/sp_bpe.h"
#include "nn/models/gpt2_import.h"
#include "nn/serialize.h"

using namespace nn;

namespace {
std::string ReadBinary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help") || !args.has("dir") || !args.has("out")) {
        std::cout <<
            "usage: gpt2_import --dir DIR --out FILE [options]\n"
            "  --dir DIR     model.safetensors and vocab.json + merges.txt (GPT-2)\n"
            "                or tokenizer.json (KoGPT2) of a GPT-2 model\n"
            "  --out FILE    MiniGPT checkpoint to write\n"
            "  --block N     context length to keep (first N learned positions) [1024]\n"
            "  --heads N     attention heads                          [n_embd / 64]\n";
        return args.has("help") ? 0 : 2;
    }
    try {
        const std::string dir = args.str("dir", "");
        std::unique_ptr<Tokenizer> tok_ptr;
        if (std::ifstream(dir + "/vocab.json")) {
            ByteBpeTokenizer* t = new ByteBpeTokenizer(
                ByteBpeTokenizer::from_gpt2(ReadBinary(dir + "/vocab.json"), ReadBinary(dir + "/merges.txt")));
            tok_ptr.reset(t);
            std::printf("tokenizer: byte-level BPE, %d merges, %d special tokens, vocabulary %d\n", t->num_merges(),
                        t->num_specials(), t->vocab_size());
        } else {
            SpBpeTokenizer* t = new SpBpeTokenizer(SpBpeTokenizer::from_hf_json(ReadBinary(dir + "/tokenizer.json")));
            tok_ptr.reset(t);
            std::printf("tokenizer: character BPE with word markers, %d merges, %d added tokens, vocabulary %d\n",
                        t->num_merges(), t->num_added(), t->vocab_size());
        }
        const Tokenizer& tok = *tok_ptr;

        const auto tensors = read_safetensors(dir + "/model.safetensors");
        const GPTConfig cfg = gpt2_config(tensors, static_cast<int>(args.i("heads", 0)),
                                          static_cast<int>(args.i("block", 0)));
        if (cfg.vocab_size != tok.vocab_size()) throw std::runtime_error("the tokenizer and the weights disagree on the vocabulary size");
        Rng rng(0);
        MiniGPT model(cfg, rng);
        load_gpt2_weights(model, tensors);
        std::printf("model: layers %d, heads %d, embd %d, context %d, parameters %zu\n", cfg.n_layer, cfg.n_head,
                    cfg.n_embd, cfg.block_size, model.num_parameters());

        CheckpointHeader h;
        h.model_type = model.type();
        h.config = model.config();
        const std::string out = args.str("out", "");
        save_checkpoint(out, h, tok, model.parameters());
        std::printf("saved %s\n", out.c_str());
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
