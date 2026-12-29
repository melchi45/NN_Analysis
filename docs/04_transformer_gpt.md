# 4. Transformer and mini GPT

The character MLP of chapter 3 only sees a fixed window and uses different weights for each position. **Self-attention** looks at all earlier positions of the context[^bahdanau][^vaswani][^patent_p1] and decides dynamically, based on the input, which of them matter. This chapter explains the equations and backward passes of `include/nn/layers/{layernorm,attention,transformer_block}.h` and `include/nn/models/minigpt.h`.

---

## 4.1 Overall structure

```
ids [B,T]
  ├─ wte: Embedding(V, C)          token embedding
  └─ wpe: Embedding(block_size, C) position embedding (0..T-1)
        x = tok + pos                                   [B,T,C]
  ┌──────────── TransformerBlock × n_layer ─────────────────┐
  │  x = x + Attention(LayerNorm₁(x))   ← positions exchange info │
  │  x = x + MLP(LayerNorm₂(x))         ← per-position compute    │
  │        MLP = Linear(C,4C) → GELU → Linear(4C,C)              │
  └─────────────────────────────────────────────────────────┘
  LayerNorm_f → lm_head: Linear(C, V)  → logits [B,T,V]
  → softmax CE (predict the next token at every position)
```

The MLP inside a block is **the same structure as the MLP of chapter 2**. Only the activation (GELU) and the input shape (a `[B·T, C]` matrix) differ. A transformer alternates "attention, which mixes information between positions" with "an MLP, which processes every position independently".

---

## 4.2 Scaled dot-product attention

From the input $x_t\in\mathbb{R}^C$ of each position $t$, three vectors are computed (all at once by `qkv`, a single Linear(C, 3C)):

$$
q_t = W_Q x_t,\quad k_t = W_K x_t,\quad v_t = W_V x_t
$$

- **Query** $q_t$: "what information am I looking for?"
- **Key** $k_s$: "what information do I have?"
- **Value** $v_s$: "what I actually pass on"

How much position $t$ attends to position $s$:

$$
s_{t,s} = \frac{q_t \cdot k_s}{\sqrt{d_h}}, \qquad
\alpha_{t,s} = \mathrm{softmax}_s\!\left(s_{t,s} + M_{t,s}\right), \qquad
o_t = \sum_s \alpha_{t,s}\, v_s
$$

- Why divide by $\sqrt{d_h}$[^vaswani]: with a large dimension $d_h$ the variance of the dot product grows proportionally to $d_h$, the softmax concentrates on one position (saturates) and the gradients vanish.
- **Causal mask** $M_{t,s} = 0$ for $s\le t$ and $-\infty$ for $s>t$: the model cannot see future characters. The implementation simply never computes the terms with $s>t$ and leaves them at 0 (the `t2 <= t` loops in `attention.cpp`).

Thanks to the causal mask, one sequence of length $T$ trains **T next-token predictions at the same time**, because the output at position $t$ depends only on $x_1..x_t$. `TestCausality` in `tests/test_lm.cpp` checks this: changing the token at position 5 must leave the outputs at positions 0–4 bit-identical.

### Multiple heads
The $C$ dimensions are split into $H$ heads[^vaswani] ($d_h = C/H$ each). Attention is computed independently $H$ times, the results are concatenated and mixed by `proj` (Linear(C,C)). Each head can learn a different relation (previous character, last space, start of a word, …).

---

## 4.3 Backward pass of attention

Starting from the output gradient $\partial L/\partial o_t = g_t$ (`CausalSelfAttention::backward`):

1. **Values**: $o_t = \sum_s \alpha_{t,s} v_s$
$$
\frac{\partial L}{\partial \alpha_{t,s}} = g_t\cdot v_s, \qquad
\frac{\partial L}{\partial v_s} \mathrel{+}= \alpha_{t,s}\, g_t
$$
2. **Softmax backward** (within row $t$):
$$
\frac{\partial L}{\partial s_{t,s}} = \alpha_{t,s}\left(\frac{\partial L}{\partial \alpha_{t,s}} - \sum_{s'} \alpha_{t,s'} \frac{\partial L}{\partial \alpha_{t,s'}}\right)
$$
3. **Scores**: $s_{t,s} = q_t\cdot k_s/\sqrt{d_h}$
$$
\frac{\partial L}{\partial q_t} \mathrel{+}= \frac{1}{\sqrt{d_h}}\sum_s \frac{\partial L}{\partial s_{t,s}} k_s, \qquad
\frac{\partial L}{\partial k_s} \mathrel{+}= \frac{1}{\sqrt{d_h}}\frac{\partial L}{\partial s_{t,s}} q_t
$$
4. $\partial L/\partial(q,k,v)$ is gathered into a `[B,T,3C]` tensor and passed to `qkv.backward()` (the Linear backward of chapter 2).

**Parallelization**: the forward pass is independent for every $(b,t,h)$ and is split that way. In the backward pass $dk_s, dv_s$ accumulate over several $t$, so it is split only over $(b,h)$. Different $(b,h)$ pairs write to disjoint columns of `dqkv`, so there are no race conditions.

**Cost**: the attention scores cost $O(T^2 \cdot C)$. Doubling the context length quadruples this part.

---

## 4.4 LayerNorm

Each position vector is normalized to mean 0 and variance 1[^layernorm], then scaled and shifted by learned parameters:

$$
\mu = \frac1C\sum_c x_c,\quad \sigma^2 = \frac1C\sum_c (x_c-\mu)^2,\quad
\hat x_c = \frac{x_c-\mu}{\sqrt{\sigma^2+\epsilon}},\quad y_c = \gamma_c \hat x_c + \beta_c
$$

**Backward** (with $r = 1/\sqrt{\sigma^2+\epsilon}$ and $\hat g_c = g_c\gamma_c$):

$$
\frac{\partial L}{\partial x_c} = r\left(\hat g_c - \overline{\hat g} - \hat x_c\,\overline{\hat g\,\hat x}\right),\qquad
\frac{\partial L}{\partial \gamma_c} = \sum_{rows} g_c \hat x_c,\qquad
\frac{\partial L}{\partial \beta_c} = \sum_{rows} g_c
$$

($\overline{\cdot}$ is the mean over the $C$ dimensions.) The mean and the variance depend on every $x_c$, which produces the two mean-correction terms.

LayerNorm keeps the magnitude of activations from exploding or vanishing in deep stacks. As in GPT-2, it is placed **before** each sub-layer (pre-LN)[^xiong][^gpt2]: the residual path is never normalized, which makes deep networks train stably.

---

## 4.5 Residual connections

$$
x \leftarrow x + F(x) \quad\Longrightarrow\quad \frac{\partial L}{\partial x} = \frac{\partial L}{\partial x_{out}} + \frac{\partial L}{\partial F}\frac{\partial F}{\partial x}
$$

The gradient gets a "highway" straight down to the lower layers[^resnet] without passing through $F$, so it does not vanish in deep stacks. In `TransformerBlock::backward` this is nothing more than adding the upstream gradient to the result of the sub-layer's backward pass with `add_`.

---

## 4.6 GELU

$$
\mathrm{GELU}(x) \approx \tfrac12 x\left(1+\tanh\!\left(\sqrt{2/\pi}\,(x + 0.044715x^3)\right)\right)
$$

Like ReLU, GELU passes positive values almost unchanged and pushes negative values toward 0, but it is smooth around 0, which gives more stable gradients. The tanh approximation is the one used by GPT-2.[^gelu]

---

## 4.7 Initialization (GPT-2 style)

| Parameter | Initial value |
|---|---|
| wte, wpe, qkv, fc, lm_head weights | $\mathcal N(0, 0.02^2)$ |
| attn.proj, fc_proj (outputs added to the residual stream) | $\mathcal N(0, (0.02/\sqrt{2L})^2)$ |
| Biases, LayerNorm β | 0 |
| LayerNorm γ | 1 |

Each block adds to the residual stream twice ($2L$ additions in total). Scaling the output projections by $1/\sqrt{2L}$[^gpt2] keeps the variance of the initial activations independent of the number of layers.

---

## 4.8 Parameter count

Per block (with biases):

$$
\underbrace{3C^2+3C}_{qkv} + \underbrace{C^2+C}_{proj} + \underbrace{4C^2+4C}_{fc} + \underbrace{4C^2+C}_{fc\_proj} + \underbrace{4C}_{LN\times2} = 12C^2 + 13C
$$

Total: $VC + TC + L(12C^2+13C) + 2C + CV$ (lm_head has no bias). With weight tying (section 4.12) the last term $CV$ disappears.

| Configuration | V | T | L | C | Parameters |
|---|---|---|---|---|---|
| `gpt_train` default | 49 | 64 | 4 | 64 | 210,432 |
| `gpt_train --tie-weights` | 49 | 64 | 4 | 64 | 207,296 |
| `nn_bench` | 64 | 64 | 4 | 128 | 817,920 |
| GPT-2 small (reference) | 50,257 | 1,024 | 12 | 768 | ≈124 M (weight tying)[^gpt2][^presswolf] |

(The first three rows are what the programs print, and they match the formula.)

---

## 4.9 Training loop (`apps/gpt_train.cpp`)

```cpp
for step in 0..steps:
    lr = cosine_lr(step, warmup, steps, max_lr, 0.1*max_lr)
    x, y = dataset.sequence_batch(train, B, T)     // y = x shifted by one
    opt.zero_grad()
    logits = model.forward(x, B, T)                // [B,T,V]
    loss   = ce.forward(logits, y)                 // mean over B·T positions
    model.backward(ce.backward())
    clip_grad_norm(params, 1.0)
    opt.step()                                     // AdamW(β2=0.95, wd=0.1)
    if step % eval_every == 0: measure train/val loss, save a checkpoint at the lowest val
```

The structure is the same as the classic training loop of chapter 1 (`Set_Value → Run → Set_Error → Learn`). Only the data (text), the model (transformer), the loss (CE) and the optimizer (AdamW) changed.

---

## 4.10 Generation with a KV cache

**Without a cache**, `MiniGPT::next_token_logits` runs the whole context through the model for every new token. With a context of length $t$ that costs $O(t)$ for the position-wise layers and $O(t^2)$ for attention, so generating a full window costs $O(T^2)$ (MLP) to $O(T^3)$ (attention) in total. Almost all of that work is repeated, because the keys and values of earlier positions never change: with the causal mask, position $s$ only depends on tokens $\le s$.

**With a KV cache** (`begin_generation` / `continue_generation`), every block keeps the keys $k_s$ and values $v_s$ of all positions seen so far. A new token then needs only:

1. its embedding at absolute position $t$ (`wpe` row $t$),
2. in every block: LayerNorm, the `qkv` projection **of the new position only**, appending its $k_t, v_t$ to the cache, attention of $q_t$ over the $t+1$ cached keys and values, the output projection and the MLP **of the new position only**,
3. `ln_f` and the output head for one position.

The cost per token drops to $O(t \cdot C)$ for attention plus $O(C^2)$ for the projections. The prompt itself is processed in one "prefill" call that fills the cache for all prompt positions at once. Only the logits of the last prompt position are needed, so `ln_f` and the output head run on that row alone; both work row by row, so this changes no number. For GPT-2 (V = 50,257) the head is a large share of the work: a prompt of P tokens would otherwise cost $2 \cdot P \cdot 768 \cdot 50{,}257$ multiply-adds in the head alone.

```
begin_generation(prompt)   -> forward_incremental(prompt)   cache: [0 .. P-1]
continue_generation(tok)   -> forward_incremental({tok})     cache: [0 .. P]
continue_generation(tok)   -> forward_incremental({tok})     cache: [0 .. P+1]   ...
```

**Exactness.** `CausalSelfAttention::forward_cached` performs the same floating-point operations in the same order as the full `forward()`; only the source of $k, v$ differs. The cached logits are therefore **bit-identical** to a full recomputation while the context fits in the window (`TestKVCache` in `tests/test_lm.cpp` measures a maximum difference of exactly 0).

**When the window is full.** Every cached key carries the position it was computed at.
- **Learned positions** only go up to `block_size`, so the cache cannot be shifted. `continue_generation` rebuilds it with one prefill of the most recent `block_size/2` tokens and then continues incrementally. The model then temporarily sees a shorter context than the recompute path, which always uses the last `block_size` tokens.
- **RoPE** (section 4.16) makes scores depend only on relative positions, so the cache **slides**: the oldest row is dropped and positions keep increasing. No recomputation is needed. For a 1-layer model this equals recomputing the last `block_size` tokens exactly. With 2 or more layers, the cached keys of deeper layers were computed while their tokens could still see older context. The sliding cache therefore carries information from beyond the window, as in sliding-window attention[^longformer], and is close to but not identical with the recompute path (measured in chapter 6.9).

In both cases the output is identical to `--no-kv-cache` within the first window.

Memory: $2 \cdot L \cdot T \cdot C$ values (for the defaults $2\cdot4\cdot64\cdot64 = 32{,}768$ floats, 128 KB).

**The cache on the GPU** (CUDA builds, `--kv-device gpu`, or `auto` for models from about $2^{23}$ multiply-adds per token). Each sequence then keeps one GPU buffer of $L \times 2 \times T \times C$ floats (layer $l$'s keys, then its values), allocated once at full `block_size` and reused. A step describes its new rows in one small upload: for row $r$ the sequence it belongs to, the cache row it fills (it attends to all rows up to that one) and its absolute position. The embedding rows are gathered on the GPU, so every following layer finds its input there and runs there too: LayerNorm, the projections, GELU and the residual additions need no change. Attention is two kernels per layer:

1. `kv_append`: rotates $q$ and $k$ of the new rows (RoPE) and writes their $k$ and $v$ into the cache rows;
2. `kv_attend`: one block per (new row, head). Eight warps share the cached rows; the lanes of a warp read one key row together and add up the dot product, then the softmax, then each warp's share of the weighted sum of values, added in warp order.

Only the logits of the last row of each sequence come back to the host. The sums run in a different order than on the CPU, so the logits agree to rounding, not bit for bit. Runs on the same GPU are reproducible. The sliding window (RoPE) moves the rows down by one with a copy into a second buffer; learned positions rebuild the cache with a prefill, as on the host. Limits: a head size of at most 256 and at most 9,728 cached rows, the scores of one row in shared memory.

**Fewer launches per step** (chapter 6.33). A step of the cache on the GPU launches about 15 kernels per layer, each one costing about 10 µs of CPU time under Windows. Two changes cut this cost; neither changes a single sum.

- **Fusion.** Each Linear layer's bias goes into the next element-wise step instead of a pass of its own: the qkv bias into `kv_append`, the fc bias into GELU, and the biases of the two output projections into one kernel that also adds the residual and applies the next LayerNorm (the following block's `ln1`, or `ln_f`). A layer then needs 9 launches.
- **A CUDA graph.** A decoding step (one new token per sequence) is recorded once and then replayed with a single launch. The graph replays the same kernels on the same addresses, so everything a step reads lives in fixed buffers: the per-step table (now also the token ids and position ids) is uploaded into the same buffer each step, and attention reserves room for all `block_size` rows. Buffers allocated while the step is recorded stay with the graph until it is dropped, at the next prompt. The first decoding step after a prompt runs without the graph, so every weight is on the GPU before recording. If recording fails, the step runs with plain launches.

The logits of the three variants (one launch per operation, fused, graph) are equal bit for bit.

**16-bit weights for generation** (chapter 6.34). After these changes a step's GPU time is the time to read the weights: every product of a decoding step reads its whole weight matrix for one row per sequence. With `--gen-precision bf16` (or `fp16`) the fused and graph steps read a 16-bit copy instead (section 2.8.2): the weights of the four products of each block and of the head are rounded once, on the GPU, and kept there next to the float weights; each product rounds its input rows to the same format and sums in float (`cublasGemmEx`). The copies are made again after each new prompt, like the graph, so samples taken during training see the current weights. This halves the bytes per token but changes the logits by the rounding, so unlike fusion and the graph it is an option, not the default. With a separate head (no weight tying) every product is a `Linear` layer, and the steps then give the logits of the CPU's mixed-precision path (`--precision bf16`) up to the order of the sums.

---

## 4.12 Weight tying

The token embedding $E = $ `wte` $\in\mathbb{R}^{V\times C}$ maps a token to a vector, and the output head $W \in \mathbb{R}^{V\times C}$ maps a vector to a score per token. With `--tie-weights` the same matrix is used for both[^presswolf]: $\text{logits} = h\,E^\top$. Since `wte.weight` already has the `[out = V, in = C]` layout of a `Linear(C, V)`, the head is the same `ops::linear_forward` kernel applied to the embedding table.

The gradient of a shared parameter is the **sum** of the gradients of all its uses:

$$
\frac{\partial L}{\partial E} = \underbrace{G^\top H}_{\text{output head}} + \underbrace{\sum_{k:\,id_k=v} \frac{\partial L}{\partial x_k}}_{\text{embedding lookup}}
$$

Because every `backward()` *adds* into `Parameter::grad`, no special handling is needed: `head_backward` and `Embedding::backward` both add into `wte.grad`. The tied model's gradient check (`TestTiedGPT`) confirms this. Tying removes $V \cdot C$ parameters (3,136 for the defaults); in GPT-2 small it saves 38.6 M parameters.

---

## 4.13 Gradient accumulation and resumable training

**Gradient accumulation** (`--grad-accum N`) runs N micro-batches of B sequences before each optimizer step. Each micro-batch's loss gradient is scaled by $1/N$ and added into `Parameter::grad`, so the update equals the update for one batch of $N\cdot B$ sequences:

$$
\frac{1}{NB}\sum_{i=1}^{NB} \nabla \ell_i = \frac{1}{N}\sum_{j=1}^{N} \Big( \frac{1}{B}\sum_{i \in \text{batch } j} \nabla \ell_i \Big)
$$

Memory stays that of B sequences. `TestGradAccumulation` checks that one batch of 4 and two accumulated batches of 2 give the same gradient (difference $6\times10^{-17}$ in double precision).

**Resumable training** (`--state FILE`, `--resume`) saves everything that determines the rest of a run at every evaluation (`include/nn/train_state.h`):

| Saved item | Why it is needed |
|---|---|
| current weights, in full precision | the float32 model checkpoint holds the *best*, not the current, weights |
| AdamW `m`, `v` and step count `t` | the update depends on the moment estimates and on the bias correction $1-\beta^t$ |
| RNG state (textual `mt19937_64` state) | the next training batches are drawn from it |
| step, best validation loss and its step | schedule position and early-stopping bookkeeping |

A resumed run is **bit-identical** to an uninterrupted one: the ctest `gpt_resume_bit_identical` stops a run at step 60, resumes it to step 120, and compares the final weight checksum and best validation loss with an uninterrupted 120-step run.

---

## 4.15 Dropout and the training/evaluation mode

Dropout[^dropout] sets each element of an activation to 0 with probability $p$ during training and scales the survivors by $1/(1-p)$ (*inverted* dropout). The expected value is unchanged:

$$
y_i = \frac{m_i}{1-p}\,x_i,\quad m_i \sim \text{Bernoulli}(1-p), \qquad \mathbb{E}[y_i] = x_i, \qquad \frac{\partial L}{\partial x_i} = \frac{m_i}{1-p}\,\frac{\partial L}{\partial y_i}
$$

The network cannot rely on any single unit, which reduces overfitting. `gpt_train --dropout p` applies it in the three places GPT-2 uses:

| Where | Code |
|---|---|
| sum of token and position embeddings | `MiniGPT::drop_emb_` |
| attention weights after the softmax: $o_t = \sum_s (\alpha_{t,s} m_{t,s}/(1-p))\, v_s$ | `CausalSelfAttention::drop_mask_` |
| output of the attention and of the MLP, before each residual addition | `TransformerBlock::drop_attn`, `drop_mlp` |

For the attention weights, the backward pass multiplies $\partial L/\partial \alpha$ by the same mask before the softmax backward; the softmax backward itself uses the unmasked $\alpha$.

**Training and evaluation mode.** `Module::set_training(bool)` switches all dropout layers. Validation losses are measured in evaluation mode, and loaded checkpoints start in evaluation mode. With $p = 0$ (the default) no random numbers are drawn, so all earlier results are reproduced exactly.

**Reproducibility.** The masks are drawn from the training RNG. That RNG is part of the training state, so a run with dropout still resumes bit-identically. The gradient check restores the mask RNG before every forward pass, so every finite-difference evaluation uses the same mask.

> Dropout is covered by U.S. patent US 9,406,017 B2 (chapter 9.5). It is implemented here for education and is off by default.

---

## 4.16 Rotary position embeddings (RoPE)

Instead of adding a learned position vector to the input, RoPE[^rope] rotates the query and key of position $p$ in every head. Each pair of dimensions $(2i, 2i+1)$ is rotated by the angle $p\,\theta_i$, with $\theta_i = 10000^{-2i/d_h}$:

$$
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} =
\begin{pmatrix} \cos p\theta_i & -\sin p\theta_i \\ \sin p\theta_i & \cos p\theta_i \end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}
\qquad (\text{same for } k)
$$

Because rotations compose, $R(p\theta)^\top R(s\theta) = R((s-p)\theta)$, the score $q'_p \cdot k'_s$ depends only on the **distance** $s - p$. The model learns relative patterns ("two characters back") that apply at any position, and it can run past `block_size`.

- **Forward**: after the `qkv` projection, q and k are rotated in place (`CausalSelfAttention::rope_rotate`); the rest of the attention is unchanged.
- **Backward**: the attention backward produces gradients with respect to the rotated q and k. A rotation is orthogonal, so the gradient with respect to the unrotated values is the inverse rotation: $\partial L/\partial q = R^\top\, \partial L/\partial q'$.
- With `--rope` the model has no `wpe` table, which saves $T \cdot C$ parameters (16,384 for block 128 and C 128). The head size must be even.
- Checked by finite differences (attention with RoPE, and a full GPT with RoPE, dropout and weight tying).

---

## 4.17 Batched generation

`generate_batch(model, prompts, n, ...)` generates several texts at once. Each sequence has its own `KVCache` (keys, values, tokens, length, absolute position). The prompts, whatever their lengths, are prefilled **in one pass**: their positions are packed one after another into one matrix of $\sum_i P_i$ rows (no padding), so every projection and MLP is one matrix product, and each row attends only to the rows of its own prompt. After that, every step processes **one new token of every sequence together**:

| Part of the step | How |
|---|---|
| embeddings, LayerNorms, `qkv`/`proj`/MLP projections, output head | one `[Bn, C]` matrix for all sequences (one `linear_forward` call instead of Bn calls) |
| attention | per sequence, against that sequence's own cache |
| full caches | per sequence: RoPE slides, learned positions rebuild |

Prefill and the steps use the same packed form (`CausalSelfAttention::forward_cached_packed`): sequence $s$ brings $n_s$ new rows (the prompt length for the prefill, 1 for a step), the projections run once over all rows, and row $t$ of sequence $s$ attends to the first $\text{past}_s + t + 1$ rows of cache $s$. The linear layers compute every output row from its input row alone, in a fixed order, so the logits equal those of prefilling each prompt on its own **bit for bit** (`TestBatchedPrefill`, maximum difference 0).

Sampling draws the sequences in order 0..N-1 from one RNG. Each sequence takes its random number in that order, and the sequences are then sampled on parallel threads (`sample_token_u`): the same tokens as sampling them one after the other, but for GPT-2's 50,257 tokens and 8 sequences 0.26 ms per step instead of 3.7 ms (chapter 6.35). With the KV cache on the GPU the logits come back through a page-locked buffer, and greedy decoding without repetition controls does not bring them back at all: `continue_generation_batch_greedy` finds the largest logit of every sequence on the GPU and returns the token ids, or -1 for a sequence whose maximum is tied or not finite, which is then sampled from its logits as before (chapter 6.36). Top-k sampling without repetition controls brings back only each sequence's candidates, the logits at least the k-th largest (`continue_generation_batch_top_k`, chapter 6.37). With greedy decoding the batched result is identical to generating each prompt separately; a test checks this for learned positions and RoPE, across the window boundary. The speed-up comes from turning N matrix-vector products into one matrix-matrix product (chapter 6.9), and for the prefill from one larger matrix product instead of N smaller ones (chapter 6.20).

---

## 4.18 How this differs from a real LLM

| Aspect | Mini GPT (this repository) | Real GPT-2/3-class LLMs |
|---|---|---|
| Tokenizer | characters, or BPE trained on the text: on characters (`--tokenizer bpe`) or GPT-2-style on bytes (`--tokenizer bytebpe`), V of a few hundred to a few thousand | byte-level BPE (V≈50k–200k) |
| Size | 10⁵–10⁶ parameters | 10⁸–10¹² parameters |
| Data | KB to MB | hundreds of billions to trillions of tokens |
| Compute | CPU, OpenMP | thousands of GPUs/TPUs, mixed precision (bf16) |
| Regularization | weight decay, early stopping, optional dropout | dropout (or none at very large scale), very large data |
| Generation | KV cache (sliding with RoPE), batched decoding of several prompts | KV cache with sliding or paged windows, continuous batching |
| Output head | separate or tied (`--tie-weights`) | usually tied (GPT-2) |
| Positions | learned absolute, or RoPE (`--rope`) | absolute (GPT-2) / RoPE (most recent models), … |
| Post-training | supervised fine-tuning on chat data (`--chat`, section 4.19), DPO on preference pairs (`dpo_train`, section 4.20) | instruction tuning, RLHF / DPO, … |

**The training principle (next-token prediction + cross-entropy + back-propagation + AdamW) is the same.**[^gpt1][^kaplan] The differences are about scale and efficiency.

---

## 4.19 Chat fine-tuning (SFT): format, loss mask and stopping

A model trained on plain text continues whatever it is given. To make it *answer* a request, it is trained further on conversations: supervised fine-tuning (SFT), the first post-training step of instruction-following models.[^instructgpt] The network, the loss and the optimizer stay the same; what changes is the data and which positions are trained (`include/nn/data/chat.h`).

**Format.** Three special tokens are appended after the vocabulary of the ordinary tokenizer (`ChatTokenizer`, ids V, V+1, V+2):

```
<|user|> reverse: abc <|assistant|> cba <|end|> <|user|> ...
```

`encode()` never produces them: a user who types `<|end|>` gets seven ordinary characters, so text cannot inject control tokens. They are added by `render_chat()` around the messages.

**Loss mask.** One conversation is one training row, starting at position 0 as at chat time and padded to T. With x = ids[0..T) and y = ids[1..T+1), a target is kept only where the next token belongs to an answer (assistant content and its `<|end|>`); all other targets are `SoftmaxCrossEntropy::kIgnore`. The loss averages over the kept targets only:

$$L = \frac{1}{|A|}\sum_{n\in A} -\log p_n(y_n), \qquad \frac{\partial L}{\partial z_{n,v}} = \begin{cases}\dfrac{p_{n,v} - [v = y_n]}{|A|} & n \in A\\[4pt] 0 & n \notin A\end{cases}$$

where A is the set of answer positions. The request still shapes the gradient: it is the context every answer position attends to; it is just never a target itself. Without the mask (`--loss-on all`) most of the gradient comes from predicting the requests, so the answers are learned more slowly at the start; on the short synthetic tasks of chapter 6.15 both settings end at the same accuracy. With no ignored rows, |A| = N and the loss is exactly the one of section 3.1, so text training is unchanged.

**Stopping.** Training includes `<|end|>` as the last answer target, so the model learns where an answer ends. At chat time the prompt is the rendered history followed by `<|assistant|>`, and generation stops when `<|end|>` is sampled (`SamplingOptions::stop_tokens`). In a batch, a sequence that has stopped is no longer sampled while the others continue.

**Starting from a pre-trained model.** `gpt_train --init-from CKPT --chat ...` loads the weights and the tokenizer of a text checkpoint. If the tokenizer has no chat tokens, `extend_vocab()` adds three rows to `wte` (and `lm_head` if untied), initialized like a new model; the old rows are copied, so the old tokens keep their ids and logits.

**Measuring.** The validation loss is computed on answer tokens only, also for `--loss-on all`, so both settings are compared on the same number. The task score is exact match: the greedy answer to each unseen request must equal the reference string. Results are in chapter 6.15.

## 4.20 Preference tuning with DPO

SFT shows the model good answers. Preference tuning also shows it bad ones: for a prompt x it gets a pair, a chosen answer $y_w$ and a rejected answer $y_l$, and learns to prefer the first. RLHF does this with a learned reward model and reinforcement learning.[^instructgpt] Direct preference optimization (DPO)[^dpo] reaches the same optimum with one loss on the pairs. It needs no reward model and no sampling during training, so it fits the engine as one more loss function (`DpoLoss`, `src/loss.cpp`; app `dpo_train`).

**Derivation.** RLHF maximizes a reward $r(x,y)$ minus a KL penalty that keeps the model $\pi_\theta$ close to a reference model $\pi_{\text{ref}}$ (the SFT model):

$$\max_{\pi}\ \mathbb{E}_{y\sim\pi}\big[r(x,y)\big] - \beta\,\mathrm{KL}\big(\pi(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)\big)$$

Its maximizer has a closed form, $\pi^*(y|x) = \pi_{\text{ref}}(y|x)\,e^{r(x,y)/\beta}/Z(x)$. Solved for the reward, this gives $r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta\log Z(x)$. The Bradley–Terry model says that people prefer $y_w$ with probability $\sigma(r(x,y_w) - r(x,y_l))$, and in that difference $Z(x)$ cancels. Fitting this probability to the pairs by maximum likelihood, with the policy itself in place of $\pi^*$, gives the DPO loss:

$$L = -\log\sigma(z),\qquad z = \beta\Big[\big(s_\theta(y_w) - s_{\text{ref}}(y_w)\big) - \big(s_\theta(y_l) - s_{\text{ref}}(y_l)\big)\Big],\qquad s(y) = \sum_{t\in\text{answer}}\log p(y_t\mid x, y_{<t})$$

$s$ is the sequence log-probability of the answer, which is minus the summed cross-entropy of its tokens under the loss mask of 4.19 (`sequence_logprobs`). $\beta$ sets how far the model may move from the reference.

**Gradient.** With $\sigma(-z)$ as the weight,

$$\frac{\partial L}{\partial s_\theta(y_w)} = -\beta\,\sigma(-z),\qquad \frac{\partial L}{\partial s_\theta(y_l)} = +\beta\,\sigma(-z),\qquad \frac{\partial s}{\partial z_{t,v}} = [v = y_t] - p_{t,v}$$

so every answer row of the chosen sequence gets the cross-entropy gradient scaled by $-\beta\sigma(-z)$, and every row of the rejected one the same gradient with the opposite sign. A pair the model already orders correctly by a wide margin ($z \gg 0$) has weight near 0. A pair it orders wrongly gets weight near $\beta$. Rows that both answers share, such as a common prefix in the same context, get equal and opposite gradients that cancel. Only the tokens from the first difference on are trained.

**In the engine.** The reference model is the starting checkpoint itself. Its sequence log-probabilities $s_{\text{ref}}$ are computed once for all pairs, before the first step, so no second copy of the weights is kept. A batch of P pairs is 2P rows: the chosen answers, then the rejected ones. `test_gradcheck` compares the gradient with finite differences in double precision. Optionally, `--sft-weight α` adds α times the cross-entropy of the chosen answers. This term keeps $s_\theta(y_w)$ from falling, a known failure of DPO when the two answers differ in a few tokens only.[^dpop][^rpo]

**Data from the model's own mistakes.** `lm_chat --eval FILE --pairs-out P` takes the reference answer as chosen and the model's greedy answer as rejected, wherever the two differ. The pairs then target exactly what the model gets wrong. Results are in chapter 6.27.


---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^bahdanau]: D. Bahdanau, K. Cho and Y. Bengio, "Neural machine translation by jointly learning to align and translate," *ICLR*, 2015. arXiv:1409.0473.
[^vaswani]: A. Vaswani et al., "Attention is all you need," *NeurIPS*, 2017. arXiv:1706.03762.
[^patent_p1]: US 10,452,978 B2, "Attention-based sequence transduction neural networks," Google LLC, priority 2017-05-23, granted 2019-10-22, status Active (patent P1 in chapter 9.5). Not legal advice.
[^layernorm]: J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer normalization," arXiv:1607.06450, 2016.
[^xiong]: R. Xiong et al., "On layer normalization in the transformer architecture," *ICML*, 2020. arXiv:2002.04745 (pre-LN).
[^gpt2]: A. Radford et al., "Language models are unsupervised multitask learners," OpenAI technical report, 2019 (GPT-2: pre-LN, residual projection initialization scaled by 1/√N of residual layers, model sizes).
[^resnet]: K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016. arXiv:1512.03385.
[^instructgpt]: L. Ouyang et al., "Training language models to follow instructions with human feedback," *NeurIPS*, 2022. arXiv:2203.02155 (supervised fine-tuning on demonstrations, then RLHF).
[^gelu]: D. Hendrycks and K. Gimpel, "Gaussian error linear units (GELUs)," arXiv:1606.08415, 2016.
[^longformer]: I. Beltagy, M. E. Peters and A. Cohan, "Longformer: The long-document transformer," arXiv:2004.05150, 2020 (sliding-window attention).
[^dropout]: N. Srivastava et al., "Dropout: A simple way to prevent neural networks from overfitting," *JMLR* 15, 1929–1958, 2014. Dropout is also covered by US 9,406,017 B2 (patent P2 in chapter 9.5).
[^rope]: J. Su et al., "RoFormer: Enhanced transformer with rotary position embedding," arXiv:2104.09864, 2021.
[^presswolf]: O. Press and L. Wolf, "Using the output embedding to improve language models," *EACL*, 2017. arXiv:1608.05859 (weight tying).
[^gpt1]: A. Radford, K. Narasimhan, T. Salimans and I. Sutskever, "Improving language understanding by generative pre-training," OpenAI technical report, 2018.
[^kaplan]: J. Kaplan et al., "Scaling laws for neural language models," arXiv:2001.08361, 2020 (training compute ≈ 6 × parameters × tokens).
[^dpo]: R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning and C. Finn, "Direct preference optimization: Your language model is secretly a reward model," *NeurIPS*, 2023. arXiv:2305.18290.
[^dpop]: A. Pal, D. Karkhanis, S. Dooley, M. Roberts, S. Naidu and C. White, "Smaug: Fixing failure modes of preference optimisation with DPO-Positive," arXiv:2402.13228, 2024 (the chosen likelihood falls when the two answers differ in few tokens).
[^rpo]: R. Y. Pang, W. Yuan, K. Cho, H. He, S. Sukhbaatar and J. Weston, "Iterative reasoning preference optimization," arXiv:2404.19733, 2024 (DPO plus the negative log-likelihood of the chosen answer).
