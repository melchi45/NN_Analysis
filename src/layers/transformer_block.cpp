#include "nn/layers/transformer_block.h"

#include <stdexcept>

#ifdef NN_USE_CUDA
#include "device_ops.h"
#endif

namespace nn {

TransformerBlock::TransformerBlock(int n_embd, int n_head, Rng& rng, const std::string& name)
    : ln1(n_embd, name + ".ln1"),
      attn(n_embd, n_head, rng, name + ".attn"),
      ln2(n_embd, name + ".ln2"),
      fc(n_embd, 4 * n_embd, rng, true, name + ".fc"),
      fc_proj(4 * n_embd, n_embd, rng, true, name + ".fc_proj") {}

void TransformerBlock::configure(real dropout, bool rope) {
    attn.configure(dropout, rope);
    drop_attn = Dropout(dropout);
    drop_mlp = Dropout(dropout);
}

void TransformerBlock::set_rng(Rng* rng) {
    attn.set_rng(rng);
    drop_attn.set_rng(rng);
    drop_mlp.set_rng(rng);
}

void TransformerBlock::set_training(bool on) {
    Module::set_training(on);
    attn.set_training(on);
    fc.set_training(on);
    gelu.set_training(on);
    fc_proj.set_training(on);
    drop_attn.set_training(on);
    drop_mlp.set_training(on);
}

Tensor TransformerBlock::forward(const Tensor& x) {
    Tensor h = drop_attn.forward(attn.forward(ln1.forward(x)));
    h.add_(x);  // residual 1
    Tensor m = drop_mlp.forward(fc_proj.forward(gelu.forward(fc.forward(ln2.forward(h)))));
    m.add_(h);  // residual 2
    return m;
}

Tensor TransformerBlock::forward_cached(const Tensor& x, std::vector<real>& k_cache,
                                       std::vector<real>& v_cache, long long pos0) {
    // Identical to forward() (in evaluation mode) except for the attention
    // call: LayerNorm and the MLP work position by position, so they only see
    // the new positions.
    Tensor h = attn.forward_cached(ln1.forward(x), k_cache, v_cache, pos0);
    h.add_(x);
    Tensor m = fc_proj.forward(gelu.forward(fc.forward(ln2.forward(h))));
    m.add_(h);
    return m;
}

Tensor TransformerBlock::forward_cached_batch(const Tensor& x,
                                             const std::vector<std::vector<real>*>& k_caches,
                                             const std::vector<std::vector<real>*>& v_caches,
                                             const std::vector<long long>& positions) {
    // Position-wise parts run as one [Bn, C] matrix; only the attention needs
    // each sequence's own cache.
    Tensor h = attn.forward_cached_batch(ln1.forward(x), k_caches, v_caches, positions);
    h.add_(x);
    Tensor m = fc_proj.forward(gelu.forward(fc.forward(ln2.forward(h))));
    m.add_(h);
    return m;
}

Tensor TransformerBlock::forward_cached_packed(const Tensor& x,
                                              const std::vector<std::vector<real>*>& k_caches,
                                              const std::vector<std::vector<real>*>& v_caches,
                                              const std::vector<long long>& positions,
                                              const std::vector<int>& counts) {
    Tensor h = attn.forward_cached_packed(ln1.forward(x), k_caches, v_caches, positions, counts);
    h.add_(x);
    Tensor m = fc_proj.forward(gelu.forward(fc.forward(ln2.forward(h))));
    m.add_(h);
    return m;
}

Tensor TransformerBlock::forward_cached_device(const Tensor& x, const dev::KvStep& step, int layer) {
    Tensor h = attn.forward_cached_device(ln1.forward(x), step, layer);
    h.add_(x);
    Tensor m = fc_proj.forward(gelu.forward(fc.forward(ln2.forward(h))));
    m.add_(h);
    return m;
}

Tensor TransformerBlock::forward_cached_device_fused(const Tensor& x, const Tensor& xn, const dev::KvStep& step,
                                                     int layer, const LayerNorm& next, Tensor& out_n,
                                                     HalfTensor* const* w16) {
#ifdef NN_USE_CUDA
    // 9 launches instead of 15: four products, kv_append (+ qkv bias),
    // kv_attend, bias + residual + ln2, bias + GELU, bias + residual + next.
    // With 16-bit weights each product adds one launch that rounds its input.
    auto bias = [](const Linear& l) { return l.has_bias() ? &l.bias.value : nullptr; };
    auto product = [&](const Tensor& in, const Linear& l, int k) {
        return w16 ? dev::linear_forward_hw(in, *w16[k], nullptr, l.out_features())
                   : dev::linear_forward(in, l.weight.value, nullptr, l.out_features());
    };
    Tensor q3 = product(xn, attn.qkv, 0);
    Tensor a = dev::kv_attention(q3, step, layer, attn.n_head(), attn.rope(), attn.rope_theta(), bias(attn.qkv));
    Tensor h = product(a, attn.proj, 1);
    Tensor hn = dev::bias_residual_layernorm_(h, bias(attn.proj), x, ln2.gamma.value, ln2.beta.value, ln2.eps());
    Tensor f = product(hn, fc, 2);
    dev::bias_gelu_(f, bias(fc));
    Tensor y = product(f, fc_proj, 3);
    out_n = dev::bias_residual_layernorm_(y, bias(fc_proj), h, next.gamma.value, next.beta.value, next.eps());
    return y;
#else
    (void)x;
    (void)xn;
    (void)step;
    (void)layer;
    (void)next;
    (void)out_n;
    (void)w16;
    throw std::logic_error("forward_cached_device_fused: CUDA support was not compiled in");
#endif
}

Tensor TransformerBlock::backward(const Tensor& dy) {
    // residual 2: the gradient flows both through the MLP and straight through
    Tensor dh = ln2.backward(fc.backward(gelu.backward(fc_proj.backward(drop_mlp.backward(dy)))));
    dh.add_(dy);
    // residual 1
    Tensor dx = ln1.backward(attn.backward(drop_attn.backward(dh)));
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
