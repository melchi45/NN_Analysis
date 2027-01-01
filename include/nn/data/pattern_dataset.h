// Loader for the classic pattern files (data/*.dat):
//   <id> <in_1> ... <in_n> <out_1> ... <out_m>
// The tensor version of the classic Pattern class: all patterns are stored in
// two matrices so a mini-batch is just a set of rows.
#pragma once

#include <string>
#include <vector>

#include "nn/random.h"
#include "nn/tensor.h"

namespace nn {

class PatternDataset {
public:
    static PatternDataset load(const std::string& path, int n_in, int n_out);

    int size() const { return X.rows(); }
    int n_in() const { return X.cols(); }
    int n_out() const { return Y.cols(); }

    // z-score every input column (mean 0, std 1); what was subtracted and divided
    // by stays in `mean` and `stddev`, as new inputs need the same
    void standardize();

    // Copy rows idx[begin..end) into xb / yb / labels
    void gather(const std::vector<int>& idx, int begin, int end, Tensor& xb, Tensor& yb,
                std::vector<int>& labels) const;

    Tensor X;                 // [N, n_in]
    Tensor Y;                 // [N, n_out]  (one-hot targets)
    std::vector<int> label;   // argmax of each Y row
    std::vector<double> mean, stddev;  // of each input column; empty before standardize()
};

// 0..n-1 shuffled with the given generator
std::vector<int> shuffled_indices(int n, Rng& rng);

}  // namespace nn
