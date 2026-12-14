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
- `linear_forward`: every row $n$ is independent, so the loop over rows is parallelized with OpenMP. The dot product uses 8 independent accumulators, so the compiler can vectorize it with SIMD without `-ffast-math`.[^ieee754]
- `linear_backward`: $dX$ is parallelized over rows and $dW$ over output neurons $o$. Each thread writes only its own rows, so there are no race conditions.
- With `-DNN_USE_CUDA=ON`, large products ($N \cdot I \cdot O \ge 2^{22}$) run the same three equations as cuBLAS GEMMs instead (`src/ops_cuda.cpp`); the comment at the top of that file maps each equation to its column-major call. Measurements are in chapter 6.11.
- Work below $N\cdot I\cdot O < 2^{15}$ is not parallelized, because opening a parallel region costs more than the computation (tiny networks such as iris).

### 2.2.1 Why one matrix product equals the neurons of chapter 1

The substitution is exact, not an approximation: the definition of the matrix product **is** the neuron's weighted sum. In chapter 1, sample $n$ entering neuron $o$ computes the left equation; the definition of $C = AB$ is the right one.

$$
z_{no} = \sum_i w_{oi}\, x_{ni} \qquad\qquad C_{no} = \sum_i A_{ni}\, B_{io}
$$

With $A = X$ and $B = W^\top$, $(W^\top)_{io} = W_{oi}$, so the two sums are the same symbol for symbol. Five facts turn the whole layer into one product:

1. **Matrix product = weighted sum.** Cell $(n, o)$ of $XW^\top$ is row $n$ of $X$ (one sample) dotted with row $o$ of $W$ (the weights of one neuron), as above.
2. **Neurons in a layer do not depend on each other.** An MLP has no links inside a layer, so the $O$ neurons can be computed in any order or at once: they become the $O$ columns of $Y$.
3. **Samples do not depend on each other.** $W$ is fixed during the forward pass, so the $N$ samples can be stacked as the $N$ rows of $X$ and $Y$.
4. **Activation and bias act element by element.** $f(Y)$ applies $f$ to each cell; the bias adds the same $b$ to every row ($\mathbf{1}b^\top$, broadcasting), or becomes one more column of $W$ fed by a constant input 1.
5. **The backward pass is the chain rule in the same form.** The hidden error $\sum_o \delta_{no} w_{oi}$ is again a row dotted with a column, $(GW)_{ni}$. The loss is a sum over samples and differentiation is linear, so the per-sample gradients $\delta_o a_i$ add up to $(G^\top X)_{oi}$. With $N = 1$ this is exactly the online update of chapter 1; with the whole training set, the epoch update (section 2.4).

Only the order of the floating-point additions changes, so results can differ in the last bits.[^ieee754]

![One cell of Y = XWᵀ is one neuron computing on one sample](images/neuron_to_matrix.svg)

The figure highlights one cell: row 1 of $X$ (sample 1) meets column 1 of $W^\top$ (the three links into neuron 1), and the product $0.5\cdot1 - 1\cdot2 + 2\cdot0 = -1.5$ is both cell $(1,1)$ of $Y$ and the weighted sum of neuron 1 in the chapter 1 picture. The other three cells are the same picture with another neuron or another sample.

![Animation: Y = XWᵀ filled one cell at a time while the matching neuron and links light up](images/neuron_to_matrix_anim.svg)

The animation repeats every 10 s: Y starts empty, then the four (sample, neuron) pairs are visited in the order a chapter 1 loop would visit them, 2 s each. `linear_forward` computes all four in one call. Both figures are generated by `python tools/make_neuron_matrix_svg.py` (illustrative numbers, no bias); the animation uses only CSS, so it also plays in GitHub's Markdown view. With "reduce motion" set in the operating system it holds the first cell.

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

**Separating gradient computation from the weight update**[^llmc] is the most important design change. It lets the same layer be trained with SGD or AdamW, and it lets the gradients be checked against numerical differentiation.

Implemented layers:

| Layer | File | Forward | Backward |
|---|---|---|---|
| Linear | `layers/linear.h` | $XW^\top+b$ | section 2.2 |
| Sigmoid | `layers/activations.h` | $\sigma(x)$ | $dy\cdot y(1-y)$ |
| Tanh | 〃 | $\tanh x$ | $dy\cdot(1-y^2)$ |
| ReLU[^relu] | 〃 | $\max(0,x)$ | $dy\cdot[x>0]$ |
| GELU[^gelu] | 〃 | $\tfrac12 x(1+\tanh(\sqrt{2/\pi}(x+0.044715x^3)))$ | analytic derivative |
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

Standard distributions such as `std::normal_distribution` are implementation-defined: with the same seed, MSVC and libstdc++ produce different initial weights. `nn::Rng` (`include/nn/random.h`) builds uniform and normal (Box–Muller) sampling and shuffling only on top of the output of `std::mt19937_64`, which the standard specifies bit for bit.[^mt][^boxmuller][^shuffle] As a result, **the same seed gives the same learning curve on Windows (MSVC) and Linux (g++)**. In chapter 6 the final iris loss is 0.0214841 with both compilers.

---

## 2.6 Gradient checking

When back-propagation is written by hand, a single wrong sign tends to fail silently: the model still learns, just worse. `tests/test_gradcheck.cpp` compares the analytic gradient of every layer with central differences, element by element:[^bengio2012]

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
- MSVC only supports OpenMP 2.0[^openmp], so loop variables are always signed `int` and `collapse` is not used.
- Cygwin's libgomp has a very large delay per parallel region, so the default is OFF on Cygwin.
- The number of threads is controlled with the environment variable `OMP_NUM_THREADS`.

---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^ieee754]: IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic* (floating-point addition is not associative, so reordering a sum changes the result).
[^mt]: M. Matsumoto and T. Nishimura, "Mersenne Twister," *ACM TOMACS* 8(1), 3–30, 1998; T. Nishimura, "Tables of 64-bit Mersenne twisters," *ACM TOMACS* 10(4), 348–357, 2000; `std::mt19937_64` is specified exactly by ISO/IEC 14882:2017.
[^boxmuller]: G. E. P. Box and M. E. Muller, "A note on the generation of random normal deviates," *Annals of Mathematical Statistics* 29(2), 610–611, 1958.
[^shuffle]: R. Durstenfeld, "Algorithm 235: Random permutation," *Communications of the ACM* 7(7), 420, 1964 (Fisher–Yates shuffle).
[^bengio2012]: Y. Bengio, "Practical recommendations for gradient-based training of deep architectures," arXiv:1206.5533, 2012 (mini-batches, finite-difference gradient checking).
[^openmp]: OpenMP Architecture Review Board, *OpenMP C and C++ Application Program Interface*, Version 2.0, March 2002.
[^llmc]: A. Karpathy, *llm.c*, https://github.com/karpathy/llm.c (explicit forward/backward passes of GPT-2 in C; used as inspiration, no code copied).
[^relu]: V. Nair and G. E. Hinton, "Rectified linear units improve restricted Boltzmann machines," *ICML*, 2010.
[^gelu]: D. Hendrycks and K. Gimpel, "Gaussian error linear units (GELUs)," arXiv:1606.08415, 2016.
