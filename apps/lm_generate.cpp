// Generate text from any saved language model checkpoint (char_mlp or gpt,
// char or bpe tokenizer).
//
//   lm_generate --ckpt gpt.ckpt --prompt "Attention " --tokens 400
//   lm_generate --ckpt gpt.ckpt --prompts "The |A neuron |Attention " --tokens 200

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "nn/args.h"
#include "nn/models/attention_export.h"
#include "nn/models/language_model.h"
#include "nn/models/minigpt.h"
#include "nn/ops.h"

using namespace nn;

namespace {

std::vector<std::string> Split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream is(s);
    while (std::getline(is, cur, sep)) out.push_back(cur);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    Args args(argc, argv);
    if (args.has("help") || !args.has("ckpt")) {
        std::cout <<
            "usage: lm_generate --ckpt FILE [options]\n"
            "  --prompt TEXT     start of the text        [\"The \"]\n"
            "  --prompts A|B|C   several prompts, generated as one batch\n"
            "  --tokens N        tokens to generate       [400]\n"
            "  --temperature X   sampling temperature     [0.8]\n"
            "  --top-k N         sample among the k best  [0 = all]\n"
            "  --top-p P         sample among the most likely tokens whose probabilities\n"
            "                    add up to P (nucleus)   [1 = off]\n"
            "  --repetition-penalty X  >1: tokens already generated become less likely [1 = off]\n"
            "  --no-repeat-ngram N     never repeat an N-gram of tokens [0 = off]\n"
            "  --penalize-prompt       the two above also count the prompt's tokens\n"
            "  --no-kv-cache     recompute the whole context for every token\n"
            "  --kv-device D     auto | cpu | gpu: where the KV cache and the generation\n"
            "                    steps run (gpu: CUDA builds)                    [auto]\n"
            "  --gpu-steps S     plain | fused | graph: how a GPT step with the cache on the\n"
            "                    GPU is launched (chapter 6.33; same numbers)   [graph]\n"
            "  --gen-precision P fp32 | bf16 | fp16: weights of the GPU steps (fused or graph);\n"
            "                    16 bits read half the bytes, the logits change by the\n"
            "                    rounding (chapter 6.34)                         [fp32]\n"
            "  --attention-out F write the attention weights of --prompt (GPT only) to JSON file F\n"
            "                    and exit; plot with tools/plot_attention.py\n"
            "  --seed N          random seed              [1]\n";
        return args.has("help") ? 0 : 2;
    }
    try {
        std::unique_ptr<Tokenizer> tok;
        std::unique_ptr<LanguageModel> model = load_language_model(args.str("ckpt", ""), tok);
        std::fprintf(stderr, "loaded %s model, %zu parameters, %s tokenizer, vocabulary %d, context %d\n",
                     model->type().c_str(), model->num_parameters(), tok->kind().c_str(),
                     model->vocab_size(), model->context_size());

        if (args.has("attention-out")) {
            MiniGPT* gpt = dynamic_cast<MiniGPT*>(model.get());
            if (!gpt) {
                std::cerr << "--attention-out needs a GPT checkpoint\n";
                return 2;
            }
            std::vector<int> ids = tok->encode(args.str("prompt", "The "), true);
            if (ids.empty()) ids.push_back(0);
            const std::string path = args.str("attention-out", "attention.json");
            export_attention_json(*gpt, *tok, ids, path);
            std::fprintf(stderr, "wrote attention of %zu tokens (%d layers x %d heads) to %s\n",
                         std::min(ids.size(), static_cast<size_t>(gpt->context_size())), gpt->cfg().n_layer,
                         gpt->cfg().n_head, path.c_str());
            return 0;
        }
        SamplingOptions so;
        so.temperature = static_cast<real>(args.d("temperature", 0.8));
        so.top_k = args.i("top-k", 0);
        so.top_p = static_cast<real>(args.d("top-p", 1.0));
        so.repetition_penalty = static_cast<real>(args.d("repetition-penalty", 1.0));
        so.no_repeat_ngram = args.i("no-repeat-ngram", 0);
        so.penalize_prompt = args.has("penalize-prompt");
        so.use_cache = !args.has("no-kv-cache");
        model->set_kv_device(parse_kv_device(args.str("kv-device", "auto")));
        if (args.has("gpu-steps")) {
            const std::string steps = args.str("gpu-steps", "graph");
            auto* gpt = dynamic_cast<MiniGPT*>(model.get());
            if (!gpt) throw std::runtime_error("--gpu-steps needs a GPT checkpoint");
            if (steps != "plain" && steps != "fused" && steps != "graph")
                throw std::runtime_error("unknown --gpu-steps '" + steps + "' (plain, fused or graph)");
            gpt->set_decode_fusion(steps != "plain");
            gpt->set_decode_graph(steps == "graph");
        }
        if (args.has("gen-precision")) {
            auto* gpt = dynamic_cast<MiniGPT*>(model.get());
            if (!gpt) throw std::runtime_error("--gen-precision needs a GPT checkpoint");
            const Precision p = parse_precision(args.str("gen-precision", "fp32"));
            if (p != Precision::fp32 && args.str("gpu-steps", "graph") == "plain")
                throw std::runtime_error("--gen-precision bf16/fp16 needs --gpu-steps fused or graph");
            gpt->set_decode_precision(p);
        }
        ops::cuda_enabled();  // initializes CUDA (CUDA builds) before the clock starts
        const auto t0 = std::chrono::steady_clock::now();
        // Generation speed on stderr: the tokens after the prompt per second.
        auto report = [&](size_t generated) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "generated %zu tokens in %.2f s (%.0f tokens/s), KV cache on the %s\n", generated,
                         sec, sec > 0 ? static_cast<double>(generated) / sec : 0.0,
                         model->kv_on_gpu() ? "GPU" : "CPU");
        };
        Rng rng(static_cast<uint64_t>(args.i("seed", 1)));
        const int n = args.i("tokens", 400);

        if (args.has("prompts")) {
            std::vector<std::vector<int>> prompts;
            for (const std::string& p : Split(args.str("prompts", ""), '|')) {
                std::vector<int> ids = tok->encode(p, true);
                if (ids.empty()) ids.push_back(0);
                prompts.push_back(ids);
            }
            std::vector<std::vector<int>> outs = generate_batch(*model, prompts, n, so, rng);
            size_t generated = 0;
            for (size_t i = 0; i < outs.size(); ++i) generated += outs[i].size() - prompts[i].size();
            report(generated);
            for (size_t i = 0; i < outs.size(); ++i)
                std::printf("---- [%zu] ----\n%s\n", i, tok->decode(outs[i]).c_str());
            return 0;
        }
        std::vector<int> prompt = tok->encode(args.str("prompt", "The "), true);
        if (prompt.empty()) prompt.push_back(0);
        std::vector<int> out = generate(*model, prompt, n, so, rng);
        report(out.size() - prompt.size());
        std::printf("%s\n", tok->decode(out).c_str());
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
