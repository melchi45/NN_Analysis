// Binary checkpoint format (little endian, float32 weights):
//
//   "NNCK" u32 version (2; version 1 files are still read)
//   string model_type
//   u32 n_config, n_config x (string key, i32 value)
//   string tokenizer_kind ("char" | "bpe" | "bytebpe" | "chat"; version >= 2 only, v1 means char)
//   tokenizer (char: u32 vocab, vocab x u32 code point; bpe: char part,
//              u32 n_merges, n x (i32 a, i32 b); bytebpe: u32 format 1,
//              u32 pre-split 1 (GPT-2), u32 n_merges, n x (i32 a, i32 b)
//              [format 2, GPT-2's vocabulary: u32 has_map, 256 x i32 byte id,
//              u32 n_specials, n x string];
//              chat: string inner kind, inner tokenizer, u32 number of special tokens)
//   u32 n_params, n_params x (string name, u32 ndim, ndim x i32 dim, data f32[])
//
// The same file works on every platform and for both float and double builds.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nn/tensor.h"

namespace nn {

class Tokenizer;

namespace io {
void write_u32(std::ostream& out, uint32_t v);
uint32_t read_u32(std::istream& in);
void write_i32(std::ostream& out, int32_t v);
int32_t read_i32(std::istream& in);
void write_string(std::ostream& out, const std::string& s);
std::string read_string(std::istream& in);
void write_u64(std::ostream& out, uint64_t v);
uint64_t read_u64(std::istream& in);
void write_f64(std::ostream& out, double v);
double read_f64(std::istream& in);
// Exact copy of a tensor's values in the build's own precision (float or
// double); the element size is stored and checked on load.
void write_tensor_exact(std::ostream& out, const Tensor& t);
void read_tensor_exact(std::istream& in, Tensor& t);
}  // namespace io

struct CheckpointHeader {
    std::string model_type;
    std::map<std::string, int> config;
};

void save_checkpoint(const std::string& path, const CheckpointHeader& header,
                     const Tokenizer& tokenizer, const std::vector<Parameter*>& params);

// Reads header and tokenizer only (to construct the model first).
void read_checkpoint_header(const std::string& path, CheckpointHeader& header,
                            std::unique_ptr<Tokenizer>& tokenizer);

// Loads the parameter values into an already constructed model.
// Names and shapes must match exactly.
void load_checkpoint_params(const std::string& path, const std::vector<Parameter*>& params);

}  // namespace nn
