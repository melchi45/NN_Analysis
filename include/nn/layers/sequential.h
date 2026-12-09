// A stack of layers applied one after another (an MLP is a Sequential of
// Linear + activation layers).
#pragma once

#include <utility>
#include <vector>

#include "nn/module.h"

namespace nn {

class Sequential : public Layer {
public:
    Sequential& add(LayerPtr layer) {
        if (layer) layers_.push_back(std::move(layer));
        return *this;
    }
    template <class T, class... A>
    T& emplace(A&&... args) {
        T* p = new T(std::forward<A>(args)...);
        layers_.push_back(LayerPtr(p));
        return *p;
    }

    Tensor forward(const Tensor& x) override {
        Tensor h = x;
        for (auto& l : layers_) h = l->forward(h);
        return h;
    }
    Tensor backward(const Tensor& dy) override {
        Tensor g = dy;
        for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) g = (*it)->backward(g);
        return g;
    }
    void collect_parameters(std::vector<Parameter*>& out) override {
        for (auto& l : layers_) l->collect_parameters(out);
    }
    std::string name() const override { return "Sequential"; }

    size_t size() const { return layers_.size(); }
    Layer& operator[](size_t i) { return *layers_[i]; }

private:
    std::vector<LayerPtr> layers_;
};

}  // namespace nn
