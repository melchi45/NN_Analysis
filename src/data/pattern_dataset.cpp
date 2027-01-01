#include "nn/data/pattern_dataset.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace nn {

PatternDataset PatternDataset::load(const std::string& path, int n_in, int n_out) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);

    std::vector<real> xs, ys;
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        std::istringstream ls(line);
        double id;
        if (!(ls >> id)) continue;  // blank line
        for (int i = 0; i < n_in + n_out; ++i) {
            double v;
            if (!(ls >> v)) {
                throw std::runtime_error(path + ":" + std::to_string(line_no) + ": expected " +
                                         std::to_string(n_in + n_out) + " values after the id");
            }
            (i < n_in ? xs : ys).push_back(static_cast<real>(v));
        }
    }
    const int n = static_cast<int>(xs.size() / n_in);
    PatternDataset ds;
    ds.X = Tensor({n, n_in});
    ds.Y = Tensor({n, n_out});
    for (size_t i = 0; i < xs.size(); ++i) ds.X[i] = xs[i];
    for (size_t i = 0; i < ys.size(); ++i) ds.Y[i] = ys[i];
    ds.label.resize(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) {
        int best = 0;
        for (int c = 1; c < n_out; ++c)
            if (ds.Y.at(r, c) > ds.Y.at(r, best)) best = c;
        ds.label[static_cast<size_t>(r)] = best;
    }
    return ds;
}

void PatternDataset::standardize() {
    const int n = X.rows(), d = X.cols();
    mean.clear();
    stddev.clear();
    for (int c = 0; c < d; ++c) {
        double m = 0, var = 0;
        for (int r = 0; r < n; ++r) m += X.at(r, c);
        m /= n;
        for (int r = 0; r < n; ++r) var += (X.at(r, c) - m) * (X.at(r, c) - m);
        const double sd = std::sqrt(var / n) + 1e-8;
        for (int r = 0; r < n; ++r) X.at(r, c) = static_cast<real>((X.at(r, c) - m) / sd);
        mean.push_back(m);
        stddev.push_back(sd);
    }
}

void PatternDataset::gather(const std::vector<int>& idx, int begin, int end, Tensor& xb,
                            Tensor& yb, std::vector<int>& labels) const {
    const int b = end - begin;
    xb = Tensor({b, n_in()});
    yb = Tensor({b, n_out()});
    labels.resize(static_cast<size_t>(b));
    for (int k = 0; k < b; ++k) {
        const int r = idx[static_cast<size_t>(begin + k)];
        for (int c = 0; c < n_in(); ++c) xb.at(k, c) = X.at(r, c);
        for (int c = 0; c < n_out(); ++c) yb.at(k, c) = Y.at(r, c);
        labels[static_cast<size_t>(k)] = label[static_cast<size_t>(r)];
    }
}

std::vector<int> shuffled_indices(int n, Rng& rng) {
    std::vector<int> idx(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) idx[static_cast<size_t>(i)] = i;
    for (int i = n - 1; i > 0; --i) {  // Fisher-Yates with our portable RNG
        const int j = rng.randint(i + 1);
        std::swap(idx[static_cast<size_t>(i)], idx[static_cast<size_t>(j)]);
    }
    return idx;
}

}  // namespace nn
