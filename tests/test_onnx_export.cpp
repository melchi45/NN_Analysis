// Chapter 5.4: an MLP written as an ONNX file. The layout is read back here with a
// few lines of Protocol Buffers. With NN_USE_ONNX, ONNX Runtime runs the files and
// has to give the numbers of this library.
//
//   test_onnx_export                         the unit tests
//   test_onnx_export MODEL DATA MIN          (ONNX builds) accuracy of a file of mlp_train

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "nn/layers/dropout.h"
#include "nn/layers/layernorm.h"
#include "nn/models/mlp.h"
#include "nn/onnx_export.h"
#include "test_util.h"
#ifdef NN_USE_ONNX
#include <onnxruntime_cxx_api.h>

#include "nn/data/pattern_dataset.h"
#endif

using namespace nn;

namespace {

// field number -> values, in the order of the file; numbers as text
using Fields = std::map<int, std::vector<std::string>>;

Fields read_message(const std::string& s) {
    Fields f;
    size_t i = 0;
    const auto varint = [&] {
        uint64_t v = 0;
        for (int shift = 0;; shift += 7) {
            if (i >= s.size() || shift > 63) throw std::runtime_error("broken message");
            const uint64_t b = static_cast<unsigned char>(s[i++]);
            v |= (b & 127) << shift;
            if (b < 128) return v;
        }
    };
    while (i < s.size()) {
        const uint64_t key = varint();
        if (key % 8 == 0) {
            f[static_cast<int>(key >> 3)].push_back(std::to_string(varint()));
        } else if (key % 8 == 2) {
            const uint64_t n = varint();
            if (n > s.size() - i) throw std::runtime_error("broken message");
            f[static_cast<int>(key >> 3)].push_back(s.substr(i, static_cast<size_t>(n)));
            i += static_cast<size_t>(n);
        } else {
            throw std::runtime_error("unexpected wire type");
        }
    }
    return f;
}

bool refused(Sequential& net, const OnnxOptions& o = {}) {
    try {
        to_onnx(net, o);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void TestLayout() {
    Rng rng(1);
    auto net = make_mlp({4, 300, 3}, "relu", "none", rng);
    OnnxOptions o;
    o.mean = {1, 2, 3, 4};
    o.stddev = {5, 6, 7, 8};
    o.softmax = true;
    Fields model = read_message(to_onnx(*net, o));
    CHECK(model[1].at(0) == "7" && read_message(model[8].at(0))[2].at(0) == "13");
    Fields graph = read_message(model[7].at(0));
    std::string ops, last = "input";
    for (const std::string& n : graph[1]) {
        Fields node = read_message(n);
        ops += node[4].at(0) + " ";
        CHECK(node[1].at(0) == last);  // a chain
        last = node[2].at(0);
    }
    CHECK(ops == "Sub Div Gemm Relu Gemm Softmax ");
    CHECK(last == "output");
    std::map<std::string, Fields> constants;
    for (const std::string& t : graph[5]) {
        Fields tensor = read_message(t);
        constants[tensor[8].at(0)] = tensor;
    }
    CHECK(constants.size() == 6);
    Fields w = constants["layer0.weight"];
    CHECK((w[1] == std::vector<std::string>{"300", "4"}) && w[2].at(0) == "1" && w[9].at(0).size() == 300 * 4 * 4);
    const Linear& fc = dynamic_cast<Linear&>((*net)[0]);
    uint32_t bits = 0;
    for (size_t b = 0; b < 4; ++b) bits |= static_cast<uint32_t>(static_cast<unsigned char>(w[9].at(0)[5 * 4 + b])) << (8 * b);
    float value;
    std::memcpy(&value, &bits, 4);
    CHECK(value == static_cast<float>(fc.weight.value[5]));
}

void TestRefused() {
    Rng rng(1);
    Sequential empty, no_linear, unknown, gap;
    no_linear.emplace<ReLU>();
    unknown.emplace<Linear>(2, 2, rng);
    unknown.emplace<LayerNorm>(2);
    gap.emplace<Linear>(2, 3, rng);
    gap.emplace<Linear>(4, 1, rng);
    CHECK(refused(empty) && refused(no_linear) && refused(unknown) && refused(gap));
    auto net = make_mlp({2, 1}, "relu", "none", rng);
    OnnxOptions o;
    o.mean = o.stddev = {1};
    CHECK(refused(*net, o));
    o.mean = {1, 2};
    CHECK(refused(*net, o));
    bool failed = false;
    try {
        save_onnx("no/such/folder/a.onnx", *net);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    CHECK(failed);
}

#ifdef NN_USE_ONNX
std::vector<float> run(const std::string& model, std::vector<float> x, int64_t columns) {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "test"};
    Ort::Session session(env, model.data(), model.size(), Ort::SessionOptions{});
    const int64_t shape[] = {static_cast<int64_t>(x.size()) / columns, columns};
    Ort::Value in = Ort::Value::CreateTensor<float>(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault), x.data(), x.size(), shape, 2);
    const char* in_name = "input";
    const char* out_name = "output";
    auto out = session.Run(Ort::RunOptions{nullptr}, &in_name, &in, 1, &out_name, 1);
    const float* y = out[0].GetTensorData<float>();
    return std::vector<float>(y, y + out[0].GetTensorTypeAndShapeInfo().GetElementCount());
}

void TestSameNumbers() {
    Rng rng(3);
    for (const char* act : {"sigmoid", "tanh", "relu", "gelu"})
        for (const bool extras : {false, true}) {
            auto net = make_mlp({5, 64, 32, 3}, act, extras ? "none" : "sigmoid", rng);
            if (extras) net->emplace<Dropout>(real(0.5));
            net->set_training(false);
            for (size_t i = 0; i < net->size(); ++i) (*net)[i].set_training(false);
            OnnxOptions o;
            if (extras) {
                o.mean = {1, -2, 0.5f, 100, 0};
                o.stddev = {2, 0.1f, 3, 50, 1};
                o.softmax = true;
            }
            const int rows = 200;
            Tensor x({rows, 5}), z({rows, 5});
            rng.fill_normal(x, real(2));
            std::vector<float> raw(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                raw[i] = static_cast<float>(x[i]);
                z[i] = extras ? (x[i] - o.mean[i % 5]) / o.stddev[i % 5] : x[i];
            }
            const Tensor y = net->forward(z);
            const std::vector<float> got = run(to_onnx(*net, o), raw, 5);
            CHECK(got.size() == y.size());
            double worst = 0;
            for (int r = 0; r < rows; ++r) {
                double sum = 0, top = y.at(r, 0);
                for (int c = 1; c < 3; ++c) top = std::max<double>(top, y.at(r, c));
                for (int c = 0; c < 3; ++c) sum += std::exp(y.at(r, c) - top);
                for (int c = 0; c < 3; ++c) {
                    const double want = extras ? std::exp(y.at(r, c) - top) / sum : y.at(r, c);
                    worst = std::max(worst, std::fabs(want - got[static_cast<size_t>(r * 3 + c)]));
                }
            }
            std::printf("  %s%s: largest difference %.1e\n", act, extras ? ", standardized, softmax" : "", worst);
            CHECK(worst < 2e-6);
        }
}

int Accuracy(const std::string& file, const std::string& data, double minimum) {
    std::ifstream in(file, std::ios::binary);
    std::stringstream model;
    model << in.rdbuf();
    const PatternDataset ds = PatternDataset::load(data, 4, 3);  // the raw numbers
    std::vector<float> x(ds.X.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(ds.X[i]);
    const std::vector<float> y = run(model.str(), x, 4);
    int right = 0;
    for (size_t r = 0; r < ds.label.size(); ++r)
        right += std::max_element(&y[r * 3], &y[r * 3] + 3) - &y[r * 3] == ds.label[r];
    std::printf("ONNX Runtime: accuracy %.4f (%d/%d)\n", static_cast<double>(right) / ds.size(), right, ds.size());
    return right >= minimum * ds.size() ? 0 : 1;
}
#endif

}  // namespace

int main(int argc, char** argv) {
#ifdef NN_USE_ONNX
    if (argc == 4) return Accuracy(argv[1], argv[2], std::atof(argv[3]));
    TestSameNumbers();
#else
    (void)argc;
    (void)argv;
#endif
    TestLayout();
    TestRefused();
    return test::finish("test_onnx_export");
}
