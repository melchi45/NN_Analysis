#include "nn/layers/transformer_block.h"

namespace nn {

TransformerBlock::TransformerBlock(int n_embd, int n_head, Rng& rng, const std::string& name)
    : ln1(n_embd, name + ".ln1"),
      attn(n_embd, n_head, rng, name + ".attn"),
      ln2(n_embd, name + ".ln2"),
      fc(n_embd, 4 * n_embd, rng, true, name + ".fc"),
      fc_proj(4 * n_embd, n_embd, rng, true, name + ".fc_proj") {}

Tensor TransformerBlock::forward(const Tensor& x) {
    Tensor h = attn.forward(ln1.forward(x));
    h.add_(x);  // residual 1
    Tensor m = fc_proj.forward(gelu.forward(fc.forward(ln2.forward(h))));
    m.add_(h);  // residual 2
    return m;
}

Tensor TransformerBlock::forward_cached(const Tensor& x, std::vector<real>& k_cache,
                                       std::vector<real>& v_cache) {
    // Identical to forward() except for the attention call: LayerNorm and the
    // MLP work position by position, so they only see the new positions.
    Tensor h = attn.forward_cached(ln1.forward(x), k_cache, v_cache);
    h.add_(x);
    Tensor m = fc_proj.forward(gelu.forward(fc.forward(ln2.forward(h))));
    m.add_(h);
    return m;
}

Tensor TransformerBlock::backward(const Tensor& dy) {
    // residual 2: the gradient flows both through the MLP and straight through
    Tensor dh = ln2.backward(fc.backward(gelu.backward(fc_proj.backward(dy))));
    dh.add_(dy);
    // residual 1
    Tensor dx = ln1.backward(attn.backward(dh));
    dx.add_(dh);
    return dx;
}

void TransformerBlock::collect_parameters(std::vector<Parameter*>& out) {
    ln1.collect_parameters(out);
    attn.collect_parameters(out);
    ln2.collect_parameters(out);
    fc.collect_parameters(out);
    fc_proj.collect_parameters(out);
}

}  // namespace nn
