# 2. Tensor-based design: the same equations as matrices

When the back-propagation equations of chapter 1 are written as **matrix operations over a whole batch**, the same network can be represented by a few contiguous arrays instead of node and link objects. This chapter explains the core design of `include/nn/`.

---

## 2.1 Tensor

```cpp
class Tensor {            // include/nn/tensor.h
    std::vector<int>  shape_;   // e.g. {B, T, C}
    std::vector<real> data_;    // contiguous, row-major
};
struct Parameter { std::string name; Tensor value; Tensor grad; };
```

- `real` is `float` by default. Defining `NN_REAL_DOUBLE` makes it `double`; the gradient-check tests use that mode (the `nn_f64` library).
- The last dimension is treated as the columns (`cols()`) and all others together as the rows (`rows()`). A `[B,T,C]` tensor is therefore a `B*T × C` matrix, and Linear and LayerNorm handle 2-D and 3-D inputs the same way.

| Classic | Tensor version |
|---|---|
| (in·out) `BP_Link` objects | one `Linear::weight` tensor `[out, in]` |
| `value[DELTA]` of a link | the `delta_` tensors of `SGD` |
| `Base_Node::value` | a layer's output tensor |
| one `Pattern` | one row of a batch tensor |

---

## 2.2 Forward and backward pass of a Linear layer (matrix form)

For a mini-batch $X \in \mathbb{R}^{N\times I}$, weights $W \in \mathbb{R}^{O\times I}$ and bias $b\in\mathbb{R}^{O}$:

$$
Y = X W^\top + \mathbf{1} b^\top \qquad (N \times O)
$$

Given the output gradient $G = \partial L/\partial Y$:

$$
\frac{\partial L}{\partial X} = G\,W \quad (N\times I),\qquad
\frac{\partial L}{\partial W} = G^\top X \quad (O\times I),\qquad
\frac{\partial L}{\partial b} = \sum_{n} G_{n,:}
$$

$G^\top X$ collects the weight gradients $\delta_k a_j$ of chapter 1 for all $k, j$ and all samples at once. $GW$ collects the hidden-layer errors $\sum_k w_{kj}\delta_k$. **The equations are the same; only the unit of computation changed.**

Implementation: `src/ops.cpp`
- `linear_forward`: every row $n$ is independent, so the loop over rows is parallelized with OpenMP. The dot product uses 8 independent accumulators, so the compiler can vectorize it with SIMD without `-ffast-math`.
- `linear_backward`: $dX$ is parallelized over rows and $dW$ over output neurons $o$. Each thread writes only its own rows, so there are no race conditions.
- Work below $N\cdot I\cdot O < 2^{15}$ is not parallelized, because opening a parallel region costs more than the computation (tiny networks such as iris).

---

## 2.3 The Module / Layer interface

```cpp
class Module { virtual void collect_parameters(std::vector<Parameter*>&); ... };
class Layer : public Module {
    virtual Tensor forward(const Tensor& x)  = 0;  // compute output + cache what backward needs
    virtual Tensor backward(const Tensor& dy) = 0; // return dL/dx, accumulate dL/dθ into grad
};
```

| Classic method | New structure |
|---|---|
| `Run()` | `forward()` |
| error computation in `Learn()` | `backward()` |
| weight update in `Learn()` | moved to `Optimizer::step()` |
| `Epoch()` | training loop: `zero_grad()` → accumulate → `step()` |

**Separating gradient computation from the weight update** is the most important design change. It lets the same layer be trained with SGD or AdamW, and it lets the gradients be checked against numerical differentiation.

Implemented layers:

| Layer | File | Forward | Backward |
|---|---|---|---|
| Linear | `layers/linear.h` | $XW^\top+b$ | section 2.2 |
| Sigmoid | `layers/activations.h` | $\sigma(x)$ | $dy\cdot y(1-y)$ |
| Tanh | 〃 | $\tanh x$ | $dy\cdot(1-y^2)$ |
| ReLU | 〃 | $\max(0,x)$ | $dy\cdot[x>0]$ |
| GELU | 〃 | $\tfrac12 x(1+\tanh(\sqrt{2/\pi}(x+0.044715x^3)))$ | analytic derivative |
| Sequential | `layers/sequential.h` | in order | in reverse order |
| Embedding | `layers/embedding.h` | row lookup | accumulate into the used rows (chapter 3) |
| LayerNorm | `layers/layernorm.h` | chapter 4 | chapter 4 |
| CausalSelfAttention | `layers/attention.h` | chapter 4 | chapter 4 |
| TransformerBlock | `layers/transformer_block.h` | chapter 4 | chapter 4 |

---

## 2.4 Training loop

```cpp
// apps/mlp_train.cpp (abridged)
auto net = make_mlp({4,5,3}, "sigmoid", "sigmoid", rng);    // Generic_BackProp<...>(..., {4,5,3})
SGD opt(net->parameters(), 0.45f, 0.9f);
for (epoch...) for (batch...) {
    opt.zero_grad();
    Tensor out = net->forward(xb);           // Run()
    loss = mse.forward(out, yb);             // error
    net->backward(mse.backward());           // δ propagation of Learn()
    opt.step();                              // Update_Weight()
}
```

Because the MSE loss is defined as $L=\frac{1}{2N}\sum (a-t)^2$, a batch size of 1 gives exactly the gradient of chapter 1. With the full batch it becomes the epoch-averaged gradient, as in `Epoch_BP_Link`.

---

## 2.5 Portable random numbers

Standard distributions such as `std::normal_distribution` are implementation-defined: with the same seed, MSVC and libstdc++ produce different initial weights. `nn::Rng` (`include/nn/random.h`) builds uniform and normal (Box–Muller) sampling and shuffling only on top of the output of `std::mt19937_64`, which the standard specifies bit for bit. As a result, **the same seed gives the same learning curve on Windows (MSVC) and Linux (g++)**. In chapter 6 the final iris loss is 0.0214841 with both compilers.

---

## 2.6 Gradient checking

When back-propagation is written by hand, a single wrong sign tends to fail silently: the model still learns, just worse. `tests/test_gradcheck.cpp` compares the analytic gradient of every layer with central differences, element by element:

$$
\frac{\partial L}{\partial \theta_i} \approx \frac{L(\theta_i + h) - L(\theta_i - h)}{2h}, \qquad h = 10^{-5}
$$

- Rounding errors make a precise comparison impossible in float, so the test uses `nn_f64`, the same sources built with `double`.
- Tolerance: $|g_{num} - g_{ana}| \le 10^{-6} + 10^{-4}\max(|g_{num}|,|g_{ana}|)$
- For layers, the test uses $L=\sum_i y_i w_i$ with a fixed random $w$, so $\partial L/\partial y = w$ checks the gradient in an arbitrary direction.

Checked: Linear, Sigmoid, Tanh, ReLU, GELU, MLP, MSE, softmax CE, Embedding, CharMLP, LayerNorm, CausalSelfAttention, TransformerBlock and the complete MiniGPT. The results are in chapter 6.

---

## 2.7 OpenMP parallelization

Putting `#pragma omp parallel for` before a loop splits its independent iterations across cores.

- The CMake option is `NN_USE_OPENMP` (ON by default). If the compiler has no OpenMP, the project is built single-threaded automatically.
- MSVC only supports OpenMP 2.0, so loop variables are always signed `int` and `collapse` is not used.
- Cygwin's libgomp has a very large delay per parallel region, so the default is OFF on Cygwin.
- The number of threads is controlled with the environment variable `OMP_NUM_THREADS`.
