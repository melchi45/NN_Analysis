// Evaluate a saved language model checkpoint (char_mlp or gpt; char, bpe or
// bytebpe tokenizer, GPT-2's included) on a text: average loss per token, perplexity and bits per
// character, over every token of the text (not a random sample).
//
//   lm_eval --ckpt gpt.ckpt --text data/heldout.txt
//   lm_eval --ckpt gpt.ckpt --text data/tinyshakespeare.txt --val-fraction 0.1
//
// --val-fraction F scores only the last F of the tokens, the same split that
// gpt_train / charlm_train hold out with --val-fraction F on that file.

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>

#include "nn/args.h"
#include "nn/precision.h"
#include "nn/models/evaluate.h"
#include "nn/models/language_model.h"

using namespace nn;

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help") || !args.has("ckpt") || !args.has("text")) {
        std::cout <<
            "usage: lm_eval --ckpt FILE --text FILE [options]\n"
            "  --val-fraction F  score only the last F of the tokens (the training split) [0 = all]\n"
            "  --max-tokens N    score at most the first N tokens (after the split)     [0 = all]\n"
            "  --stride S        GPT: move the context window by S tokens; smaller = longer\n"
            "                    context per token, slower                [0 = context length]\n"
            "  --batch N         windows per forward pass (at most)                      [16]\n"
            "  --max-memory G    GPT: lower the batch until one forward pass needs about\n"
            "                    G GiB (logits, attention weights, activations); 0 = off [2]\n"
            "  --dump-tokens F   write the token ids of the whole text to F, one per line\n"
            "  --precision P     fp32 | bf16 | fp16 linear products                       [fp32]\n";
        return args.has("help") ? 0 : 2;
    }
    try {
        std::unique_ptr<Tokenizer> tok;
        set_matmul_precision(parse_precision(args.str("precision", "fp32")));
        std::unique_ptr<LanguageModel> model = load_language_model(args.str("ckpt", ""), tok);
        std::fprintf(stderr, "loaded %s model, %zu parameters, %s tokenizer, vocabulary %d, context %d\n",
                     model->type().c_str(), model->num_parameters(), tok->kind().c_str(),
                     model->vocab_size(), model->context_size());

        const std::string path = args.str("text", "");
        const std::string text = read_text_file(path);
        std::vector<int> tokens = tok->encode(text, true);
        // Characters the tokenizer does not know are dropped by encode();
        // report how many, since they are not scored.
        const size_t chars_in = utf8_decode(text).size();
        const size_t chars_kept = utf8_decode(tok->decode(tokens)).size();
        if (chars_kept < chars_in)
            std::fprintf(stderr, "warning: %zu of %zu characters are not in the vocabulary and were skipped\n",
                         chars_in - chars_kept, chars_in);

        if (args.has("dump-tokens")) {
            std::ofstream dump(args.str("dump-tokens", ""));
            if (!dump) throw std::runtime_error("cannot write " + args.str("dump-tokens", ""));
            for (int id : tokens) dump << id << "\n";
        }

        const double vf = args.d("val-fraction", 0.0);
        if (vf < 0.0 || vf > 1.0) throw std::runtime_error("--val-fraction must be in [0, 1]");
        if (vf > 0.0) {
            // Same split as TextDataset(tokens, vf).
            const size_t n_val = static_cast<size_t>(static_cast<double>(tokens.size()) * vf);
            tokens.erase(tokens.begin(), tokens.end() - static_cast<std::ptrdiff_t>(n_val));
        }
        const long long max_tokens = args.i("max-tokens", 0);
        if (max_tokens > 0 && tokens.size() > static_cast<size_t>(max_tokens))
            tokens.resize(static_cast<size_t>(max_tokens));

        EvalOptions opt;
        opt.stride = args.i("stride", 0);
        opt.batch = args.i("batch", 16);
        opt.max_gib = args.d("max-memory", 2.0);
        const auto t0 = std::chrono::steady_clock::now();
        const EvalResult r = evaluate_tokens(*model, *tok, tokens, opt);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::printf("text            %s%s\n", path.c_str(), vf > 0.0 ? " (held-out part)" : "");
        std::printf("tokens scored   %zu\n", r.tokens);
        std::printf("characters      %zu (%.3f per token)\n", r.characters,
                    r.tokens ? static_cast<double>(r.characters) / static_cast<double>(r.tokens) : 0.0);
        std::printf("loss            %.4f nats/token\n", r.loss());
        std::printf("perplexity      %.3f\n", r.perplexity());
        std::printf("bits per token  %.4f\n", r.bits_per_token());
        std::printf("bits per char   %.4f\n", r.bits_per_char());
        std::printf("batch           %d per forward pass%s\n", r.batch,
                    r.batch < opt.batch ? " (lowered to fit --max-memory)" : "");
        std::printf("time            %.2f s (%.0f tokens/s)\n", sec,
                    sec > 0 ? static_cast<double>(r.tokens) / sec : 0.0);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
