// Generate text from any saved language model checkpoint (char_mlp or gpt).
//
//   lm_generate --ckpt gpt.ckpt --prompt "Attention " --tokens 400

#include <cstdio>
#include <iostream>

#include "nn/args.h"
#include "nn/models/language_model.h"

using namespace nn;

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help") || !args.has("ckpt")) {
        std::cout <<
            "usage: lm_generate --ckpt FILE [options]\n"
            "  --prompt TEXT     start of the text        [\"The \"]\n"
            "  --tokens N        characters to generate   [400]\n"
            "  --temperature X   sampling temperature     [0.8]\n"
            "  --top-k N         sample among the k best  [0 = all]\n"
            "  --no-kv-cache     recompute the whole context for every token\n"
            "  --seed N          random seed              [1]\n";
        return args.has("help") ? 0 : 2;
    }
    try {
        CharTokenizer tok;
        std::unique_ptr<LanguageModel> model = load_language_model(args.str("ckpt", ""), tok);
        std::fprintf(stderr, "loaded %s model, %zu parameters, vocabulary %d, context %d\n",
                     model->type().c_str(), model->num_parameters(), model->vocab_size(),
                     model->context_size());
        SamplingOptions so;
        so.temperature = static_cast<real>(args.d("temperature", 0.8));
        so.top_k = args.i("top-k", 0);
        so.use_cache = !args.has("no-kv-cache");
        Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
        std::vector<int> prompt = tok.encode(args.str("prompt", "The "), true);
        if (prompt.empty()) prompt.push_back(0);
        std::vector<int> out = generate(*model, prompt, args.i("tokens", 400), so, rng);
        std::printf("%s\n", tok.decode(out).c_str());
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
