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

Implementation: `src/ops.cpp`, `src/gemm.cpp`
- All three products go through one cache-blocked matrix multiplication, $C \mathrel{+}= AB$, that reads $A$ and $B$ through strides: $XW^\top$, $GW$ and $G^\top X$ are the same routine with different strides, so nothing is transposed in memory first. Section 2.8 explains the blocking.
- Each element of the result is one chain of multiply-adds in a fixed order, $c \leftarrow c + a_p b_p$ for $p = 0, 1, \dots$, starting from the bias (or from the gradient already accumulated). A row therefore gives the same bits whether it is multiplied alone (decoding one token) or together with thousands of others (training, batched prefill), and whatever the number of threads.[^ieee754]
- $\partial L / \partial b$ is a column sum of $G$; each thread owns 64 columns and adds the rows in order.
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
- Every parallel loop gives the same result for any number of threads: a thread owns whole output elements, columns or rows, and sums are never split by thread. The parameter gradients of LayerNorm (64 columns per thread), the embedding backward pass (one task per token id, its rows added in their original order), AdamW and SGD (element-wise) and the gradient norm (fixed blocks of $2^{14}$ elements, added in order) follow this rule.

---

## 2.8 Cache-blocked matrix multiplication

A product of an $M\times K$ and a $K\times N$ matrix does $2MKN$ floating-point operations on only $MK + KN$ inputs, so each input can be used many times. A plain triple loop does not use that: it streams one operand from main memory again for every row. Until M3 the CPU path computed each output as a dot product of two rows and reached 50–70 GFLOP/s on 20 threads, about 5 % of what the processor can do (chapter 6.5).

`src/gemm.cpp` follows the layout of Goto and van de Geijn and of BLIS:[^goto][^blis]

1. **Pack B.** A $K_c \times N$ slice of $B$ ($K_c = 256$) is copied into panels of $NR$ columns, stored so that the micro-kernel reads them in order. A $K_c\times NR$ panel (16 KB) fits in the L1 cache.
2. **Pack A.** Each task copies an $M_c \times K_c$ block of $A$ ($M_c = 96$, 96 KB, fits in L2) into panels of $MR$ rows.
3. **Micro-kernel.** An $MR \times NR$ tile of $C$ stays in registers while $p$ runs over the $K_c$ columns: per step, one row of the $B$ panel and $MR$ values of $A$ give $MR \cdot NR$ multiply-adds. With AVX2 the tile is $6\times 16$: 12 registers of 8 floats hold the tile, 2 hold the row of $B$, 1 a broadcast value of $A$, out of 16. Without AVX2 (other CPUs, the double-precision test build) the same loop in plain C++ uses a $4\times 8$ tile that compilers vectorize with SSE2 or NEON.
4. **Threads.** The tasks are $M_c \times N_t$ tiles of $C$ ($N_t$ up to 256 columns, narrower when there are few rows so that every thread gets one). A tile of $C$ belongs to one thread, and the $K_c$ slices are added in order, so the sums do not depend on the threads.

Packing costs a copy of the whole weight matrix, which pays off only when many rows share it. Products with fewer than 16 rows (decoding: one row per sequence) skip it and read $B$ in place, 8 columns at a time; the chain of multiply-adds per element is the same, so the bits are too. The CMake option `NN_AVX2` (ON on x86-64) compiles for AVX2 and FMA; on a CPU older than Haswell (2013) the programs stop with an illegal instruction, and `-DNN_AVX2=OFF` builds the portable kernel. Results: chapter 6.28.

### 2.8.1 The loops around the products

Once the products were fast, a CPU training step spent most of its time elsewhere (chapter 6.28, observation 3). Three changes (chapter 6.29) took most of that time away.

**Attention as matrix products.** For one (batch, head) pair with queries $Q$, keys $K$ and values $V$ ($T\times h_s$ each), attention is two products around a softmax:

$$S = Q K^{\top}\ (T\times T\times h_s), \qquad P = \mathrm{softmax}(S / \sqrt{h_s})\ \text{per row, causal}, \qquad O = P V.$$

The loop version computed each score as a dot product and each output row as a weighted sum, one row at a time. Now both go through `gemm` of chapter 2.8, with the strides of the `qkv` tensor, in blocks of 64 query rows. A block $[t_0, t_1)$ needs only the keys before $t_1$, so the products skip the zero upper triangle except inside the block, which is set to zero after the softmax. The backward pass is four products, again only over the lower triangle, with $W$ the weights (times the dropout mask) and $dS$ the softmax gradient times $1/\sqrt{h_s}$:

$$dW = dO\, V^{\top}, \qquad dV \mathrel{+}= W^{\top} dO, \qquad dQ \mathrel{+}= dS\, K, \qquad dK \mathrel{+}= dS^{\top} Q.$$

Decoding with the KV cache (`attend_cached`) calls the same `gemm` for one query row. Each score and each output element is then the same chain of multiply-adds as in the full forward pass: the extra terms of the full pass have weight exactly 0 and add exactly 0. So cached generation still gives the same bits as recomputing (`test_lm`). The forward pass runs the (pair, row block) tasks in parallel. The backward pass runs pairs in parallel, or lets `gemm` split each product when there are fewer pairs than threads and each pair is large.

**Reused buffers.** A `Tensor` keeps its values in a `std::vector`, and every layer returns a new tensor. A large block comes fresh from the operating system, and each of its pages faults on first touch, so a training step paid for faulting in all its activations, gradients and the copies of the layer inputs, every step. Tensor memory now comes from a pool (`src/tensor.cpp`): blocks of 256 KiB and more are kept when they are freed and handed out again for the same size, up to 4 GiB in all. A training step frees and allocates the same shapes every time, so after the first step nearly every allocation is a reuse. Filling a new tensor and copying a large one run on all threads. This was the largest single gain: it doubled the C384 training throughput by itself.

**GELU with a vector `tanh`.** With AVX2, GELU computes $\tanh u = (e^{2u}-1)/(e^{2u}+1)$ eight values at a time, with $e^x$ from the Cephes single-precision polynomial ($2^n$ times a degree-6 polynomial on $[-\ln 2/2, \ln 2/2]$).[^cephes] Against the exact formula in double precision the largest error is $1.5\cdot 10^{-7}$ for the forward pass and $2\cdot 10^{-6}$ (relative) for the backward pass, where $1-\tanh^2$ loses digits as $\tanh$ nears 1 (`test_core`). The last partial block of 8 goes through a padded copy, so a value's result does not depend on its position. The portable build keeps `std::tanh`.

### 2.8.2 Mixed precision: 16-bit operands, float sums

A float has 1 sign bit, 8 exponent bits and 23 stored mantissa bits. Two 16-bit formats keep fewer of them:[^ieee754][^bf16]

| Format | Exponent bits | Mantissa bits | Largest value | Smallest normal | Relative spacing $2^{-m}$ |
|---|---|---|---|---|---|
| float (fp32) | 8 | 23 | $3.4\cdot 10^{38}$ | $1.2\cdot 10^{-38}$ | $1.2\cdot 10^{-7}$ |
| bf16 | 8 | 7 | $3.4\cdot 10^{38}$ | $1.2\cdot 10^{-38}$ | $7.8\cdot 10^{-3}$ |
| fp16 | 5 | 10 | 65504 | $6.1\cdot 10^{-5}$ (subnormals to $6.0\cdot 10^{-8}$) | $9.8\cdot 10^{-4}$ |

bf16 is the top half of a float: rounding a float to bf16 keeps its exponent and rounds off 16 mantissa bits, so it has the range of float and about 3 significant digits. fp16 has 3 more mantissa bits but a much smaller range: values above 65504 become infinite, and below $2^{-24}$ they become 0.

**What is stored in 16 bits.** With `--precision bf16` or `fp16` (`set_matmul_precision`, `nn/precision.h`), each `Linear` layer rounds its input $X$ and its weights $W$ to the format before the product. It keeps the rounded input for backward, in half the memory of the float copy that it keeps otherwise. Backward rounds the incoming gradient $dY$ in the same way before the two products:

$$Y = \tilde X \tilde W^{\top} + b, \qquad dX = \widetilde{dY}\, \tilde W, \qquad dW \mathrel{+}= \widetilde{dY}^{\top} \tilde X, \qquad db \mathrel{+}= \textstyle\sum_n dY_n,$$

where a tilde marks a value rounded to nearest, ties to even. The sums inside every product stay float: a sum of $K$ terms in 16 bits would lose the small terms once the total is large. The weights themselves, their gradients and the AdamW moments stay float ("master weights"), because an update $\eta\,\Delta w$ is usually far below the spacing of bf16 near $w$ and would round away.[^mixed] Everything outside the linear layers (attention, softmax, LayerNorm, GELU, the loss) runs in float as before.

**Loss scaling for fp16.** Gradients of the loss are small: with $B\cdot T = 4096$ rows, every row of $dY$ at the output already carries a factor $1/4096$, and they get smaller through the layers. In fp16, values below $2^{-24} \approx 6\cdot 10^{-8}$ round to 0 and are lost. Training therefore multiplies the gradient of the loss by a scale $S$ before backward and divides the parameter gradients by $S$ afterwards, before clipping. This changes nothing in exact arithmetic, but it moves the small values of $dY$ into the range of fp16. If $S$ is too large, a value of $S\,dY$ overflows to infinity, and the gradient norm becomes infinite or NaN. Then the step is skipped and $S$ is halved; after 2000 good steps in a row it is doubled again (`LossScaler`, `nn/optim.h`; start value `--loss-scale`, 65536). bf16 has the range of float and needs no scaling.

**On the CPU.** AVX2 has no 16-bit arithmetic, so the CPU converts. `gemm_ex` (`src/gemm.cpp`) reads 16-bit operands and converts them to float while it packs the panels of chapter 2.8, 8 values at a time with AVX2 (bf16 by a shift, fp16 with the F16C instructions). The micro-kernel and the order of the sums do not change, so a bf16 product is bit for bit the float product of the rounded values (`test_core`). The gradient $dY$ is rounded once into a 16-bit buffer and then read by both products. So the CPU gains memory, not speed.

**On the GPU.** cuBLAS multiplies 16-bit operands with float sums on the tensor cores (`cublasGemmEx`, `CUBLAS_COMPUTE_32F`). Two small kernels convert between float and 16 bits; they round exactly like the CPU functions. A step stays on the GPU as before. The rounded weights are made again for each product and freed right after, so only one layer's 16-bit weights exist at a time. Checkpoints and training states keep float weights; a state also records the precision and the fp16 loss scale, so `--resume` continues bit for bit. Results: chapter 6.30.

---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^ieee754]: IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic* (floating-point addition is not associative, so reordering a sum changes the result).
[^mt]: M. Matsumoto and T. Nishimura, "Mersenne Twister," *ACM TOMACS* 8(1), 3–30, 1998; T. Nishimura, "Tables of 64-bit Mersenne twisters," *ACM TOMACS* 10(4), 348–357, 2000; `std::mt19937_64` is specified exactly by ISO/IEC 14882:2017.
[^boxmuller]: G. E. P. Box and M. E. Muller, "A note on the generation of random normal deviates," *Annals of Mathematical Statistics* 29(2), 610–611, 1958.
[^shuffle]: R. Durstenfeld, "Algorithm 235: Random permutation," *Communications of the ACM* 7(7), 420, 1964 (Fisher–Yates shuffle).
[^bengio2012]: Y. Bengio, "Practical recommendations for gradient-based training of deep architectures," arXiv:1206.5533, 2012 (mini-batches, finite-difference gradient checking).
[^goto]: K. Goto and R. A. van de Geijn, "Anatomy of high-performance matrix multiplication," *ACM Transactions on Mathematical Software* 34(3), article 12, 2008.
[^blis]: F. G. Van Zee and R. A. van de Geijn, "BLIS: A framework for rapidly instantiating BLAS functionality," *ACM Transactions on Mathematical Software* 41(3), article 14, 2015 (the 6 × 16 AVX2 micro-kernel of its Haswell configuration).
[^cephes]: S. L. Moshier, *Cephes Mathematical Library*, `expf.c` (single-precision exponential: range reduction by $\ln 2$ split into two constants, degree-6 polynomial), https://www.netlib.org/cephes/.
[^bf16]: D. Kalamkar et al., "A study of BFLOAT16 for deep learning training," arXiv:1905.12322, 2019.
[^mixed]: P. Micikevicius et al., "Mixed precision training," *ICLR*, 2018, arXiv:1710.03740 (float master weights, 16-bit products with float sums, loss scaling).
[^openmp]: OpenMP Architecture Review Board, *OpenMP C and C++ Application Program Interface*, Version 2.0, March 2002.
[^llmc]: A. Karpathy, *llm.c*, https://github.com/karpathy/llm.c (explicit forward/backward passes of GPT-2 in C; used as inspiration, no code copied).
[^relu]: V. Nair and G. E. Hinton, "Rectified linear units improve restricted Boltzmann machines," *ICML*, 2010.
[^gelu]: D. Hendrycks and K. Gimpel, "Gaussian error linear units (GELUs)," arXiv:1606.08415, 2016.
