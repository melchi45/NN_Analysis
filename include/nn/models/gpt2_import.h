// Import of OpenAI's GPT-2 weights (Hugging Face "openai-community/gpt2"
// files: model.safetensors, vocab.json, merges.txt) into MiniGPT.
//
// GPT-2 has the architecture of MiniGPT with learned positions and tied
// weights: pre-LayerNorm blocks, GELU (tanh form), LayerNorm eps 1e-5, one
// c_attn matrix producing [q | k | v]. Its Conv1D layers store the weight as
// [in, out]; Linear stores [out, in], so those matrices are transposed.
//
//   GPT-2                       MiniGPT
//   wte.weight, wpe.weight      wte.weight, wpe.weight (first block_size rows)
//   h.i.ln_1.weight / .bias     hi.ln1.gamma / .beta        (ln_2 -> ln2)
//   h.i.attn.c_attn.weight      hi.attn.qkv.weight   (transposed)
//   h.i.attn.c_proj.weight      hi.attn.proj.weight  (transposed)
//   h.i.mlp.c_fc.weight         hi.fc.weight         (transposed)
//   h.i.mlp.c_proj.weight       hi.fc_proj.weight    (transposed)
//   ln_f.weight / .bias         ln_f.gamma / .beta
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nn/models/minigpt.h"

namespace nn {

struct SafeTensor {
    std::vector<int> shape;
    std::vector<float> data;
};

// All F32 tensors of a safetensors file (u64 header size, JSON header, data).
// A leading "transformer." in the names is removed.
std::map<std::string, SafeTensor> read_safetensors(const std::string& path);

// The MiniGPT configuration of a GPT-2 checkpoint: vocabulary, layers and
// width from the tensor shapes, head size 64 (all GPT-2 sizes) unless
// n_head > 0, context block_size (0: the full 1024 positions).
GPTConfig gpt2_config(const std::map<std::string, SafeTensor>& t, int n_head = 0, int block_size = 0);

// Copies the GPT-2 tensors into a MiniGPT built with gpt2_config().
void load_gpt2_weights(MiniGPT& model, const std::map<std::string, SafeTensor>& t);

}  // namespace nn
