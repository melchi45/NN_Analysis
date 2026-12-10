// Export of the attention weights of a MiniGPT for visualization.
//
// Runs the tokens through the model once (evaluation mode) and writes, for
// every layer and head, the T x T matrix of attention weights
// (row t = how much position t attends to each position s <= t) as JSON:
//
//   { "model": "gpt", "layers": L, "heads": H, "tokens": ["R", "O", ...],
//     "attention": [ layer ][ head ][ t ][ s ] }
//
// tools/plot_attention.py turns the file into heatmaps.
#pragma once

#include <string>
#include <vector>

#include "nn/data/tokenizer.h"
#include "nn/models/minigpt.h"

namespace nn {

// Attention weights [layer][head][t][s] for one sequence (at most block_size
// tokens; longer inputs keep their last block_size tokens).
std::vector<std::vector<std::vector<std::vector<real>>>> collect_attention(MiniGPT& model,
                                                                           std::vector<int> ids);

void export_attention_json(MiniGPT& model, const Tokenizer& tok, const std::vector<int>& ids,
                           const std::string& path);

}  // namespace nn
