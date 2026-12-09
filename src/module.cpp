#include "nn/module.h"

namespace nn {

std::vector<Parameter*> Module::parameters() {
    std::vector<Parameter*> out;
    collect_parameters(out);
    return out;
}

void Module::zero_grad() {
    for (Parameter* p : parameters()) p->grad.zero();
}

size_t Module::num_parameters() {
    size_t n = 0;
    for (Parameter* p : parameters()) n += p->value.size();
    return n;
}

}  // namespace nn
