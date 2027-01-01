#include "nn/onnx_export.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "nn/layers/activations.h"
#include "nn/layers/dropout.h"
#include "nn/layers/linear.h"

namespace nn {
namespace {

// Protocol Buffers: every field is its number and wire type, then the value.
// Field numbers from onnx.proto (https://github.com/onnx/onnx).
class Message {
public:
    void number(int field, uint64_t v) {
        varint(static_cast<uint64_t>(field) << 3);
        varint(v);
    }
    void text(int field, const std::string& s) {
        varint(static_cast<uint64_t>(field) << 3 | 2);
        varint(s.size());
        bytes_ += s;
    }
    void message(int field, const Message& m) { text(field, m.bytes_); }
    const std::string& bytes() const { return bytes_; }

private:
    void varint(uint64_t v) {
        for (; v >= 128; v >>= 7) bytes_ += static_cast<char>(v % 128 + 128);
        bytes_ += static_cast<char>(v);
    }
    std::string bytes_;
};

constexpr int kFloat = 1;       // TensorProto.DataType.FLOAT
constexpr int kAttributeInt = 2;  // AttributeProto.AttributeType.INT

class Graph {
public:
    int columns = 0;  // of the value that the next step gets
    bool begun = false;
    int first = 0;  // columns of the input

    // A named constant; its values as little-endian float32.
    std::string constant(const std::string& name, const std::vector<int>& dims, const std::vector<float>& values) {
        std::string raw(values.size() * 4, '\0');
        for (size_t i = 0; i < values.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &values[i], 4);
            for (size_t b = 0; b < 4; ++b) raw[i * 4 + b] = static_cast<char>(bits >> (8 * b) & 255);
        }
        Message t;
        for (const int d : dims) t.number(1, static_cast<uint64_t>(d));
        t.number(2, kFloat);
        t.text(8, name);
        t.text(9, raw);
        graph_.message(5, t);
        return name;
    }

    // One step; its result has a name of its own, which is returned.
    std::string step(const std::string& op, const std::vector<std::string>& inputs, const std::string& attribute = "", int value = 0) {
        const std::string name = op + "_" + std::to_string(steps_.size());
        Step s;
        s.op = op;
        s.inputs = inputs;
        s.output = name;
        s.attribute = attribute;
        s.value = value;
        steps_.push_back(s);
        return name;
    }

    std::string finish() {
        if (steps_.empty()) throw std::invalid_argument("to_onnx: the network has no layers");
        steps_.back().output = "output";
        for (const Step& s : steps_) {
            Message n;
            for (const std::string& i : s.inputs) n.text(1, i);
            n.text(2, s.output);
            n.text(4, s.op);
            if (!s.attribute.empty()) {
                Message a;
                a.text(1, s.attribute);
                a.number(3, static_cast<uint64_t>(s.value));
                a.number(20, kAttributeInt);
                n.message(5, a);
            }
            graph_.message(1, n);
        }
        graph_.text(2, "mlp");
        graph_.message(11, value("input", first));
        graph_.message(12, value("output", columns));
        Message opset;
        opset.text(1, "");  // the standard operators
        opset.number(2, 13);
        Message model;
        model.number(1, 7);  // ir_version of ONNX 1.8, the release with set 13
        model.text(2, "NN_Analysis");
        model.message(7, graph_);
        model.message(8, opset);
        return model.bytes();
    }

private:
    struct Step {
        std::string op, output, attribute;
        std::vector<std::string> inputs;
        int value = 0;
    };

    // float32 [N, columns]
    static Message value(const std::string& name, int columns) {
        Message rows, cols, shape, tensor, type, v;
        rows.text(2, "N");
        cols.number(1, static_cast<uint64_t>(columns));
        shape.message(1, rows);
        shape.message(1, cols);
        tensor.number(1, kFloat);
        tensor.message(2, shape);
        type.message(1, tensor);
        v.text(1, name);
        v.message(2, type);
        return v;
    }

    Message graph_;
    std::vector<Step> steps_;
};

std::vector<float> floats(const Tensor& t) {
    std::vector<float> v(t.size());
    const real* p = t.data();
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(p[i]);
    return v;
}

std::string add(Graph& g, Sequential& net, std::string x, const OnnxOptions& options, int& linears) {
    for (size_t i = 0; i < net.size(); ++i) {
        Layer& layer = net[i];
        if (auto* inner = dynamic_cast<Sequential*>(&layer)) {
            x = add(g, *inner, x, options, linears);
        } else if (auto* fc = dynamic_cast<Linear*>(&layer)) {
            if (!g.begun) {
                g.begun = true;
                g.first = fc->in_features();
                if (!options.mean.empty()) {
                    if (options.mean.size() != static_cast<size_t>(g.first)) throw std::invalid_argument("to_onnx: " + std::to_string(options.mean.size()) + " means for " + std::to_string(g.first) + " inputs");
                    x = g.step("Sub", {x, g.constant("mean", {g.first}, options.mean)});
                    x = g.step("Div", {x, g.constant("stddev", {g.first}, options.stddev)});
                }
            } else if (fc->in_features() != g.columns) {
                throw std::invalid_argument("to_onnx: a layer takes " + std::to_string(fc->in_features()) + " inputs, the one before gives " + std::to_string(g.columns));
            }
            // y = x W^T + b: Gemm with transB. Names of their own, as layers may share one.
            const std::string name = "layer" + std::to_string(linears++);
            std::vector<std::string> in = {x, g.constant(name + ".weight", {fc->out_features(), fc->in_features()}, floats(fc->weight.value))};
            if (fc->has_bias()) in.push_back(g.constant(name + ".bias", {fc->out_features()}, floats(fc->bias.value)));
            x = g.step("Gemm", in, "transB", 1);
            g.columns = fc->out_features();
        } else if (dynamic_cast<Dropout*>(&layer)) {
            continue;
        } else if (!g.begun) {
            throw std::invalid_argument("to_onnx: the first layer has to be a Linear");
        } else if (dynamic_cast<Sigmoid*>(&layer)) {
            x = g.step("Sigmoid", {x});
        } else if (dynamic_cast<Tanh*>(&layer)) {
            x = g.step("Tanh", {x});
        } else if (dynamic_cast<ReLU*>(&layer)) {
            x = g.step("Relu", {x});
        } else if (dynamic_cast<GELU*>(&layer)) {
            // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) from its parts: ONNX
            // has an operator for it only since set 20.
            const std::string n = x + ".";
            const std::string x3 = g.step("Mul", {g.step("Mul", {x, x}), x});
            const std::string u = g.step("Add", {x, g.step("Mul", {x3, g.constant(n + "cubic", {1}, {0.044715f})})});
            const std::string t = g.step("Tanh", {g.step("Mul", {u, g.constant(n + "scale", {1}, {0.7978845608028654f})})});
            const std::string half = g.step("Mul", {x, g.constant(n + "half", {1}, {0.5f})});
            x = g.step("Add", {half, g.step("Mul", {half, t})});
        } else {
            throw std::invalid_argument("to_onnx: cannot write the layer " + layer.name());
        }
    }
    return x;
}

}  // namespace

std::string to_onnx(Sequential& net, const OnnxOptions& options) {
    if (options.mean.size() != options.stddev.size()) throw std::invalid_argument("to_onnx: mean and stddev have different sizes");
    Graph g;
    int linears = 0;
    const std::string x = add(g, net, "input", options, linears);
    if (options.softmax && g.begun) g.step("Softmax", {x}, "axis", 1);
    std::string bytes = g.finish();
    if (bytes.size() > 0x7fffffff) throw std::invalid_argument("to_onnx: the file would be larger than 2 GiB, the limit of the format");
    return bytes;
}

void save_onnx(const std::string& path, Sequential& net, const OnnxOptions& options) {
    const std::string bytes = to_onnx(net, options);
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path);
}

}  // namespace nn
