// Deterministic random numbers.
//
// std::normal_distribution etc. are implementation defined, so the same seed
// would give different weights on MSVC, libstdc++ and libc++. Everything here
// is derived only from std::mt19937_64 (fully specified by the standard), so a
// seed reproduces the same initialization on every platform.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

#include "nn/tensor.h"

namespace nn {

class Rng {
public:
    explicit Rng(uint64_t seed = 42) : gen_(seed) {}

    // Uniform in [0, 1)
    double uniform01() { return static_cast<double>(gen_() >> 11) * (1.0 / 9007199254740992.0); }
    real uniform(real a, real b) { return static_cast<real>(a + (b - a) * uniform01()); }
    int randint(int n) { return static_cast<int>(gen_() % static_cast<uint64_t>(n)); }

    // Box-Muller transform
    real normal(real mean = 0, real stddev = 1) {
        if (has_spare_) {
            has_spare_ = false;
            return static_cast<real>(mean + stddev * spare_);
        }
        double u1 = uniform01(), u2 = uniform01();
        if (u1 < 1e-300) u1 = 1e-300;
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double two_pi = 6.283185307179586;
        spare_ = r * std::sin(two_pi * u2);
        has_spare_ = true;
        return static_cast<real>(mean + stddev * r * std::cos(two_pi * u2));
    }

    void fill_uniform(Tensor& t, real a, real b) {
        for (size_t i = 0; i < t.size(); ++i) t[i] = uniform(a, b);
    }
    void fill_normal(Tensor& t, real stddev) {
        for (size_t i = 0; i < t.size(); ++i) t[i] = normal(0, stddev);
    }

    std::mt19937_64& engine() { return gen_; }

    // Full generator state as text. The textual form of mt19937_64 is fixed
    // by the C++ standard, so a state saved on one platform restores exactly
    // on another (used to resume training bit for bit).
    std::string save_state() const {
        std::ostringstream os;
        os << gen_ << ' ' << has_spare_ << ' ' << std::hexfloat << spare_;
        return os.str();
    }
    void load_state(const std::string& s) {
        std::istringstream is(s);
        std::string spare;
        is >> gen_ >> has_spare_ >> spare;
        if (!is) throw std::runtime_error("Rng::load_state: corrupt state");
        spare_ = std::strtod(spare.c_str(), nullptr);  // hexfloat: exact round trip
    }

private:
    std::mt19937_64 gen_;
    double spare_ = 0.0;
    bool has_spare_ = false;
};

}  // namespace nn
