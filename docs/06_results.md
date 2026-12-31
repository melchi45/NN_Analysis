# 6. Measured results

Every number below was obtained by actually running the programs in this repository.

- **Environment**: Windows 11, 20 logical cores. Compilers: g++ 14.4 (Cygwin, `-O3`, single thread) and MSVC 2022 (Visual Studio 17, `/O2`, OpenMP 2.0).
- Unless stated otherwise, results are from the g++ single-thread build with `--seed 1`.
- With the same seed, MSVC and g++ give the same results (deterministic RNG, section 2.5). For example, the final stage-2 iris loss is 0.0214841 with both compilers.[^iris]

---

## 6.1 Stages 1–3: pattern classification

![iris accuracy](images/iris_accuracy.png)

| Stage | Setting | Data | Result | Reached 95% |
|---|---|---|---|---|
| 1 classic | 4-5-3 sigmoid, epoch BP, lr 0.45, mom 0.9 | iris | **147/150 (98.0%)** after 5000 epochs | epoch 295 |
| 1 classic | same, `--algo online` | iris | 100/150 (best 133), unstable | never |
| 1 classic | 2-10-2 | cross | 121/200 (best 142) | never |
| 1 classic | 4-5-2 | twoclass | 233/242 (96.3%) | – |
| 2 tensor MLP | 4-5-3 sigmoid + MSE, full-batch SGD lr 0.45 mom 0.9 | iris | **147/150 (98.0%)** after 300 epochs | epoch 34 |
| 2 tensor MLP | same, `--batch 1` | iris | 50/150 (33%), diverged | never |
| 2 tensor MLP | 2-10-2, raw inputs | cross | 84/200 (42%) | never |
| 2 tensor MLP | 2-10-2, `--standardize` | cross | **199/200 (99.5%)** | – |
| 3 CE + AdamW | 4-16-3 ReLU, softmax CE, AdamW lr 0.01, batch 16, standardized | iris | **148/150 (98.7%)** after 200 epochs | epoch 16 |
| 3 CE + AdamW | 2-16-16-2 tanh, same recipe | cross | **199/200 (99.5%)** | – |
| 3 CE + AdamW | 4-16-2 ReLU | twoclass | **242/242 (100%)** | – |

("Reached 95%" for stage 1 is the first epoch with `good` ≥ 143 at tolerance 0.5; stages 2 and 3 use argmax accuracy.)

### Observations
1. **Same equations, same result.** With the classic hyper-parameters, the stage-2 tensor MLP reaches the same accuracy (98%) as the classic network. The remaining difference is the convergence speed, which comes from the bias and from how accuracy is measured.
2. **The original hyper-parameters (lr 0.45 + momentum 0.9) are meant for batch training.** Updating after every sample with the same values is unstable or diverges in both implementations. This is why the original MFC application used `Epoch_BP_Link`.
3. **Input scale matters.**[^lecun98] The cross coordinates lie roughly between 12 and 66, so the sigmoids saturate immediately. Without standardization the MLP reaches 42%, with it 99.5%. The classic network also lacks a bias node and cannot solve this data.
4. **Softmax CE + AdamW is faster and more stable.** On iris, the number of epochs to reach 95% drops from 34 to 16. It gives the best accuracy on every data set, and this combination is the default for the language models of stages 4 and 5.

---

## 6.2 Gradient checks

`test_gradcheck` (double build) compared **78 parameter/input tensors** element by element with numerical differentiation, and all of them passed. The worst case used 0.1% of the tolerance (`worst err/allowed 0.001`).

| Target | Checked |
|---|---|
| Linear (2-D/3-D, with/without bias), Sigmoid, Tanh, ReLU, GELU | dx, weight, bias |
| MLP 4-6-5-3, MLP + softmax CE | parameters of every layer |
| MSE, softmax CE | logit gradients, probabilities sum to 1 |
| Embedding (with repeated IDs), CharMLP + CE | embedding accumulation, all parameters |
| LayerNorm, CausalSelfAttention, TransformerBlock | dx and all parameters |
| MiniGPT (2 layers, 2 heads) + CE | wte, wpe, both blocks, ln_f, lm_head |

The causality test in `test_lm` also passes: in an 8-character sequence, changing only the token at position 5 leaves the logits at positions 0–4 bit-identical and changes only positions 5–7.

---

## 6.3 Stage 4: character MLP language model

`charlm_train` defaults: context 8, embedding 24, hidden 256, batch 64, 3000 steps, AdamW lr 0.003 (cosine), **63,177 parameters**. Training text: `data/sample.txt` (9,295 characters, vocabulary 49, 8,366 train / 929 validation).

![character MLP loss](images/charlm_loss.png)

| step | train | val |
|---|---|---|
| 0 | 3.893 | 3.894 (= ln 49 = 3.892, uniform guess) |
| 250 | 1.916 | 2.252 |
| 500 | 1.343 | 2.008 |
| **1250** | 0.513 | **1.898** ← lowest, checkpoint saved |
| 2000 | 0.261 | 2.074 |
| 3000 | 0.196 | 2.130 |

The run took 8.6 seconds with g++ on a single thread.

**Overfitting**: after step 1250 the training loss keeps falling (0.51 → 0.20) while the validation loss rises (1.90 → 2.13). The 63k parameters start to memorize the 8k-character text. That is why `charlm_train` keeps the weights with the lowest validation loss (early stopping, section 3.8).

A validation loss of 1.898 is a perplexity of $e^{1.898}\approx 6.7$[^shannon]: from a uniform guess among 49 characters down to "one of about 6.7 candidates on average".

### Samples and temperature (`lm_generate --prompt "A neuron " --seed 3`)

| T | Generated text (beginning) |
|---|---|
| 0.3 | `A neuron is not twained.` / `Chapter Fixe.` / `Chapter Fixe. The Neuron` / `A neuron is not swalle. A weights. The forward. The size of the text is safe weight a little book.` |
| 0.8 | `A neuron is not nembotim mustile the wheradivis ssmemby.` / `Whight ond with weight a little book.` / `Charter Thinf donid. ...` |
| 1.3 | `A neuron in the middlen Aaxw neack is lane. The Nwuron smawis the linus calledsth. ...` |

- T=0.3: safe text that repeats the structure of the source ("Chapter …", "A neuron is …").
- T=0.8: words keep their shape, but new combinations appear.
- T=1.3: unlikely characters slip in and the spelling falls apart.

With a fixed 8-character context, the model learns the shape of words but has little sentence-level coherence.

---

## 6.4 Stage 5: mini GPT

`gpt_train` defaults: block 64, 4 layers, 4 heads, C=64, batch 16 (1,024 tokens per step), 2000 steps, AdamW lr 1e-3 (100 warmup steps + cosine), wd 0.1, clipping 1.0. **210,432 parameters** (matches the formula of section 4.8). Trained on the same `data/sample.txt`.

![mini GPT loss](images/gpt_loss.png)

| step | train | val |
|---|---|---|
| 0 | 3.921 | 3.919 (≈ ln 49) |
| 300 | 2.161 | 2.274 |
| 600 | 1.842 | 2.071 |
| **900** | 1.403 | **1.927** ← lowest, checkpoint saved |
| 1500 | 0.766 | 2.274 |
| 2000 | 0.517 | 2.625 |

| Build | Threads | Training throughput | Time for 2000 steps | Best val |
|---|---|---|---|---|
| g++ 14 `-O3` | 1 | 7,811 tok/s | 280 s | **1.9266 @ 900** |
| MSVC 2022 `/O2` + OpenMP | 20 | 15,516 tok/s | 139 s | **1.9266 @ 900** |

**The best validation loss and the step it occurs at are identical across both compilers and across 1 and 20 threads.** This is because the RNG is deterministic (section 2.5) and every output element of a parallel loop is computed by exactly one thread.

### GPT vs. character MLP on a small data set

| Model | Parameters | Best val loss | Step |
|---|---|---|---|
| Character MLP (context 8) | 63,177 | **1.898** | 1250 |
| Small mini GPT (2 layers, C=48, 4 heads, wd 0.2, lr 2e-3) | 64,416 | 1.901 | 800 |
| Default mini GPT (4 layers, C=64) | 210,432 | 1.927 | 900 |

**On a 9 KB text the GPT is not better than the character MLP.** The reasons:
- With only about 8k training characters, data rather than model capacity is the bottleneck. In 2000 steps the default GPT sees the training data about 245 times (1,024 tokens × 2000 / 8,366 characters) and overfits after step 900 (train 0.52 / val 2.63).
- The advantage of attention (using a 64-character context with position-independent weights) shows up when there is enough data. At the same size, the small GPT performs about as well as the MLP.
- With a larger text (for example the 1.1 MB tiny-shakespeare of section 5.5), overfitting should start much later and the advantage of the GPT should grow. **This was not run in this repository, so it is unverified.**

This matches the scaling view that LLMs do not improve through architecture alone: **data and model size have to grow together**.[^kaplan][^chinchilla]

### Samples (`lm_generate --prompt "Attention " --top-k 10 --seed 7`)

| Model | T | Generated text (beginning) |
|---|---|---|
| Default GPT | 0.5 | `Attention so wad the text word a a linto a the lete maigh to. The te large it the ste a large it no. ... Each tokes some t` |
| Default GPT | 0.8 | `Attention sugh a the smal wright a leargh is to loof largalie. Then larne in it the is al of a t peroraction ...` |
| Small GPT | 0.8 | `Attention othe ast sure sius is a in mall itone.` / `he side chulfor as called ando the lid a small.` / `Baticts at a and at lay neuron larg ...` |

At a validation loss around 1.9, the models learn frequent words (`the`, `large`, `layer`, `neuron`, `small`, `called`), punctuation and paragraph structure, but they cannot yet produce grammatical sentences. Character-level models usually need megabytes of data and a validation loss of about 1.3–1.5 or lower before they write grammatical text.

---

## 6.5 Performance benchmark (`nn_bench`)

`nn_bench` in full mode (each item is repeated for at least 1 second). The GPT items use L4, C128, T64, B8 (817,920 parameters).

| Item | g++ 14, 1 thread | MSVC, 1 thread | MSVC + OpenMP, 20 threads |
|---|---|---|---|
| Linear 256×256×256 forward | 16.6 GFLOP/s | 9.0 | 43.7 |
| Linear 1024×256×1024 forward | 16.1 | 9.0 | 52.7 |
| Linear 1024×512×512 forward | 17.3 | 9.2 | 54.6 |
| Linear 1024×512×512 backward | 14.2 | 4.6 | 26.6 |
| GPT training step | 270 ms | 511 ms | **102 ms** |
| GPT training throughput | 1,898 tok/s | 1,003 tok/s | **5,000 tok/s** |
| Next-token latency | 9.7 ms | 13.9 ms | 4.0 ms |

### Interpretation
- **On a single thread g++ is about 1.8–3× faster than MSVC.** The likely cause is a difference in auto-vectorization: g++ `-O3` vectorizes the 8-accumulator dot product with SIMD, while MSVC `/O2` targets SSE2 by default. Since M3 the products use an AVX2 kernel with both compilers (`NN_AVX2`), and the remaining gap was in the other loops (chapter 6.28); after the second part of M3 GCC trains about 1.1× faster than MSVC (chapter 6.29).
- **Scaling to 20 threads gives only about 5×.** The matrices are small (a few hundred dimensions), so each thread gets little work. Memory bandwidth, OpenMP synchronization and the parts that were single-threaded (LayerNorm parameter gradients, AdamW, embeddings; parallel since M3) are the bottlenecks. Larger models scale better.
- For reference, optimized BLAS libraries reach tens to over 100 GFLOP/s per core on modern CPUs. These numbers are from the simple loops of the first version. The cache-blocked kernel of chapter 2.8 reaches 83–98 GFLOP/s on one thread and up to 590 GFLOP/s on 20 (chapter 6.28); the GPU path is in chapters 6.11–6.14.
- The stage-5 training throughput differs from the benchmark because the model sizes differ (C=64 vs. 128). The amount of computation is roughly $6 \times$ parameters $\times$ tokens.[^kaplan]

---

## 6.6 Test results (ctest)

All 17 tests pass with both toolchains (MSVC: fresh build directory).

| Test | g++ 14 (Cygwin, 1 thread) | MSVC 2022 + OpenMP |
|---|---|---|
| test_core | ✅ | ✅ |
| test_gradcheck | ✅ | ✅ |
| classic_iris | ✅ | ✅ |
| mlp_iris_classic_settings | ✅ | ✅ |
| mlp_iris_ce_adamw | ✅ | ✅ |
| mlp_cross_ce_adamw | ✅ | ✅ |
| test_lm | ✅ | ✅ |
| charlm_sample_text | ✅ | ✅ |
| lm_generate_charlm | ✅ | ✅ |
| gpt_sample_text | ✅ | ✅ |
| lm_generate_gpt | ✅ | ✅ |
| bench_quick | ✅ | ✅ |
| gpt_resume_bit_identical | ✅ | ✅ |
| charlm_resume_bit_identical | ✅ | ✅ |
| mlp_resume_bit_identical | ✅ | ✅ |
| gpt_rope_dropout_bpe | ✅ | ✅ |
| lm_generate_batch | ✅ | ✅ |
| Total time | about 15 s | a few seconds per test (excluding the first-run delay of new executables on Windows) |

On Windows, freshly built executables can be delayed by tens of seconds the first time they run (probably an antivirus scan). Running the same tests again takes 1–2 seconds each. The Linux/macOS results (GitHub Actions) can be seen in the CI of the pull request.

---

## 6.7 Summary

| Stage | Main change | Result |
|---|---|---|
| 1 | MFC removed, CMake, classic bugs fixed | iris 98% (original behaviour preserved) |
| 2 | node/link objects → tensors/matrices | same accuracy with the same settings; identical results across compilers |
| 3 | softmax CE, AdamW, gradient checks | converges 2× faster; 78 tensors pass the gradient check |
| 4 | tokenization, embeddings, next-character prediction | val loss 3.89 → 1.90 (perplexity 49 → 6.7) |
| 5 | self-attention, transformer, GPT | val loss 1.93; overfitting is the bottleneck on small data; 5× speed-up with 20 threads |
| + | KV cache, weight tying, gradient accumulation, resumable training (6.8) | 24× faster generation; exact equivalence checks pass |
| + | dropout, RoPE, sliding KV cache, BPE, batched generation; tiny-shakespeare (6.9) | 1.1 MB text: val 1.60 nats/char (perplexity 5.0) with BPE + RoPE + dropout; no overfitting |
| M6 | chat format, loss mask, supervised fine-tuning (6.15) | 0.81 M parameters answer 99.9 % of unseen synthetic requests exactly (6 tasks) |
| + | KV cache on the GPU (6.32) | GPT-2 small: 163 instead of 69 tokens/s for one sequence, 402 instead of 183 for 8; same greedy text |
| + | fused kernels, a CUDA graph per step, top-k without slow exponentials (6.33) | GPT-2 small: 224 tokens/s for one sequence, 925 for 8 (6.32: 163 and 402); same logits bit for bit |
| + | 16-bit weights for generation, `--gen-precision` (6.34) | GPT-2 small: 325 instead of 225 tokens/s for one sequence (bf16; fp16 321); held-out loss unchanged to four digits |
| + | batch sampling in parallel, greedy in one pass (6.35) | GPT-2 small, 8 prompts: 1,935 instead of 1,087 tokens/s (bf16); same tokens |
| + | greedy token picked on the GPU, logits through pinned memory (6.36) | GPT-2 small, 8 prompts: 2,420 instead of 1,975 tokens/s (bf16); same tokens |
| + | top-k candidates selected on the GPU (6.37) | GPT-2 small, 8 prompts, top-k 40: 2,390 instead of 1,933 tokens/s (bf16), with top-p 0.9 2,386 instead of 1,441; same tokens |
| M6 | fixed request set with automatic checks, `lm_chat --eval-set` (6.38) | the same 100 requests in English and Korean: GPT-2 Dolly SFT 0.214, KoGPT2 SFT 0.208, GPT-2 Korean SFT 0.076; arithmetic 0 for all |
| M6 | SFT on synthetic skill instructions, mixed with Dolly (6.39) | request-set score of GPT-2 Dolly SFT 0.214 → 0.382: rewrites 1 → 10 of 15, Dolly test loss +0.06; arithmetic still 0 of 10 |
| M6 | calculator calls during generation, `lm_chat --calculator` (6.40) | the same SFT with results written as calls `<<7+5=12>>12`: arithmetic 9 of 10 on the request set (0 without calls, 1 with the calculator off), score 0.382 → 0.494, held-out sums 92 %, Dolly test loss unchanged |
| M6 | the same skills and calculator in Korean on KoGPT2, `skill_tasks.py --lang ko` (6.41) | request-set score of KoGPT2 SFT 0.208 → 0.345: arithmetic 0 → 7 of 10 with the calculator, held-out sums 80 %; rewrites only 1 → 3 of 15; Korean Dolly test loss +0.13; the calculator now appends results without a space for Metaspace tokenizers |
| M6 | wider calculator data, `skill_tasks.py --arith wide` (6.42) | square roots 8 → 10 of 10 (English) and 1 → 7 of 9 (Korean) on the old skill test; unseen wordings "buy" and 상자 now answered, English arithmetic 10 of 10; operands still copied wrongly (English 7 → 9, Korean 17 → 30) |
| M6 | calls checked against the request, `lm_chat --check-calls` (6.43) | 57 miscopied operands repaired, none made wrong: Korean held-out sums 95 → 108 (wide model), request-set arithmetic 10 of 10 and score 0.381; English skill test 90.5 → 91.2 % |
| M6 | base model from scratch on TinyStories, BPE on 2.2 GB in segments (6.31) | 29 M parameters, 4.85 h on one GPU: held-out loss 1.297 nats/token (0.46 bits per character), coherent simple stories |

---

## 6.8 KV cache, weight tying, gradient accumulation and resume

All numbers from the g++ 14 single-thread build (`-O3`).

### Correctness checks

| Feature | Check | Result |
|---|---|---|
| KV cache | cached logits vs. full recomputation, prefill of 3 tokens + 5 incremental tokens, with and without tying (`test_lm`) | max difference **0** (bit-identical) |
| KV cache | greedy `generate()` with and without the cache inside one window | identical token sequences |
| Weight tying | finite-difference gradient check of the tied GPT; `wte` receives gradient from both uses (`test_gradcheck`) | worst error 0.2% of the tolerance |
| Gradient accumulation | 1 batch of 4 sequences vs. 2 accumulated batches of 2 (`test_gradcheck`, double) | max difference 6.25 × 10⁻¹⁷ |
| Resume | training state round trip: weights, AdamW, RNG, then 3 more steps in both copies (`test_lm`) | identical checksums |
| Resume | `gpt_train` stopped at step 60 and resumed to 120 vs. 120 uninterrupted steps, with `--grad-accum 2 --tie-weights` (`gpt_resume_bit_identical`) | same checksum `6fabddb4384070ae`, same best val loss |
| Defaults unchanged | `gpt_train` default run, validation loss at step 100, before vs. after this change | 2.5525 in both (same RNG order) |

### Generation speed with the KV cache

`nn_bench` (L4, C128, T64, 817,920 parameters), greedy generation of 63 tokens filling one window:

| Mode | Tokens/s |
|---|---|
| recompute the whole context per token | 254 |
| KV cache | **5,971 (23.6×)** |

End to end, `lm_generate` with the stage-5 checkpoint and 400 generated characters (including process start and model loading) takes 0.29 s with the cache and 1.21 s with `--no-kv-cache`. The first 64 characters are identical. After that the outputs differ, because the cache is rebuilt from the last half window (section 4.10).

The text samples in section 6.4 were generated before the KV cache existed. They correspond to `--no-kv-cache` today, and only their first 64 characters are reproduced with the cache enabled.

### Weight tying on the sample text

| Model | Parameters | Best val loss | Step |
|---|---|---|---|
| Default mini GPT (separate `lm_head`) | 210,432 | **1.927** | 900 |
| Same with `--tie-weights` | 207,296 | 1.976 | 900 |

Tying removes 3,136 parameters (V·C) but does not improve the validation loss on this 9 KB text: the 49-character vocabulary makes the output matrix tiny, and overfitting, not parameter count, is the bottleneck. In large-vocabulary models tying saves tens of millions of parameters (38.6 M in GPT-2 small) and is standard practice.

---

## 6.9 Dropout, RoPE, BPE, batched generation and tiny-shakespeare

### Correctness checks (g++ 14, all in ctest)

| Feature | Check | Result |
|---|---|---|
| Defaults unchanged | MLP final loss, char-MLP best val, GPT val at step 100, before vs. after this change | 0.0214841 / 1.8984 @ 1250 / 2.5525: identical |
| Dropout | finite-difference check with a fixed mask; evaluation mode is the identity | pass (0.0% of the tolerance) |
| Dropout modes | GPT with p = 0.3 in evaluation mode vs. the same weights without dropout | difference **0**; training mode draws a new mask every pass |
| RoPE | gradient check of attention with RoPE, and of a GPT with dropout + RoPE + tying | pass (worst 0.6% of the tolerance) |
| RoPE sliding cache, 1 layer | cached logits vs. recomputing the last `block_size` tokens, 16 tokens with block 8 | difference **0** before and after sliding |
| RoPE sliding cache, 2 layers | same | 0 inside the window, 0.003 after sliding (longer effective context, section 4.10) |
| Batched generation | 3 prompts of lengths 1/3/6, 12 greedy tokens past the window, learned positions and RoPE | identical to separate generation |
| BPE | round trip (English + Korean), deterministic training, checkpoint v2 save/load | pass |
| Checkpoint v1 | hand-written version-1 file loads as a character checkpoint | identical logits |
| Resume | `gpt_train` with dropout + RoPE + tying + accumulation; `charlm_train` with BPE + accumulation; `mlp_train` stopped after 40 of 80 epochs | all bit-identical to uninterrupted runs |

### Generation speed (g++ 14, 1 thread, `nn_bench`: L4, C128, T64)

| Mode | Tokens/s |
|---|---|
| one sequence, recompute the context per token | 241 |
| one sequence, KV cache | 5,787 (24.0×) |
| 8 prompts, one after another (KV cache) | 5,595 |
| 8 prompts, batched (KV cache) | **7,623 (1.4×)** |

Batching turns 8 matrix-vector products into one matrix-matrix product for the projections and the MLP. On one thread the gain is moderate (1.4×), because per-sequence attention and the small matrix sizes limit it. Batching pays off more with larger models and with multi-threading, where one bigger matrix product parallelizes better than eight small ones.

### tiny-shakespeare (1.1 MB)

Data: tiny-shakespeare, 1,115,394 characters (public domain; downloaded, not committed). The last 10% is used for validation. Build: MSVC 2022 + OpenMP, 20 threads. All three runs use the same model size and schedule: block 128, 4 layers, 4 heads, C = 128, batch 16 (2,048 tokens per step), 2,000 steps, AdamW lr 1e-3 with 100 warmup steps and cosine decay, seed 1.

![tiny-shakespeare loss per character](images/tinyshakespeare_loss.png)

| Run | Parameters | Tokens (train) | Chars/token | Val loss per token | **Val loss per character** | Train/val gap per char | Throughput | Time |
|---|---|---|---|---|---|---|---|---|
| A: char, learned positions | 826,368 | 1,003,855 | 1.000 | 1.770 | **1.770** | 0.15 | 5,184 tok/s | 13 min |
| B: char, RoPE + dropout 0.1 | 809,984 | 1,003,855 | 1.000 | 1.687 | **1.687** | 0.15 | 4,039 tok/s | 17 min |
| C: BPE 512, RoPE + dropout 0.1 | 924,416 | 452,833 | 2.217 | 3.550 | **1.601** | 0.20 | 3,877 tok/s | 18 min |

(Loss per character = loss per token ÷ characters per token. The best validation loss of every run occurred at the last step, 2,000.)

**Observations**

1. **More data removes the overfitting seen on the 9 KB text.** In all three runs the validation loss is still falling at step 2,000, and train and validation stay close. On the sample text the same architecture overfitted after about 900 steps (6.4).
2. **RoPE + dropout beat learned positions:** 1.770 → 1.687 per character with 16,384 fewer parameters (no `wpe` table). This run changes two things at once, so it does not separate the contribution of RoPE from that of dropout. Both are known to help, and the gap of 0.08 is visible from step 200 onward.
3. **BPE is the best per character (1.601).** With 2.2 characters per token, a 128-token context covers about 280 characters instead of 128, and each step processes 2.2× more text. Part of the gain is therefore *more text seen in the same number of steps*, not only better modelling; per unit of text seen the comparison would be closer. The larger vocabulary adds 114,432 embedding/output parameters. The BPE run has the largest train/val gap, because it passes over its 453 k training tokens about 9 times, compared with about 4 times for the character runs.
4. **Cost.** RoPE and dropout cost about 22% throughput in this implementation: the rotation angles are recomputed in every forward pass (the cos/sin values could be cached), and the masks are drawn serially. BPE adds a larger output layer (V = 512).
5. **Perplexity.** 1.601 nats per character is $e^{1.601} \approx 5.0$, which means the model chooses between about 5 characters on average. That compares with 65 for a uniform guess and 6.7 for the char-MLP on the small text. For reference, the nanoGPT README[^nanogpt] reports a best validation loss of 1.4697 on this data set for a character-level GPT with 6 layers, 6 heads, 384 channels and a 256-character context. That is about 10.8 M parameters by the formula of section 4.8, roughly 13× more than run A. The README also gives about 1.88 for a smaller CPU configuration with context 64, 4 layers, 4 heads and 128 channels. Run A uses the same width and depth with a 128-character context and reaches 1.770.

**Samples** (`--prompt ROMEO: --temperature 0.8 --top-k 20`, best checkpoint, KV cache):

| Run | Generated text (beginning) |
|---|---|
| A | `ROMEO:` / `Sis may songs son which out live make of first` / `A heaven that I be the hath chopad but to contry!` / `KING RICHARD III:` / `Doth is not us you sue with we lits every this dond,` |
| B | `ROMEO:` / `What be she worse, but love you know to tready.` / `POMPEY:` / `Why, sir?` / `BRUTUS:` / `My duke as been:` |
| C | `ROMEO: I must dost bloody gentle to friends,` / `Being cursting in the pebled of affect.` / `Fare will be a worthy grief, her traitor,` / `Or a prayer, wife the stuffer'd in his peace:` / `And yet thy heavens have home, which would not too;` |

All three learned the format of a play: speaker names in capitals followed by a colon, verse lines and blank lines between speeches. The BPE model produces mostly real words and nearly metrical lines. The character models still invent words (`chopad`, `tready`) but get short phrases (`Why, sir?`) right.


## 6.10 Adaptive steepness and attention maps

### Classic network with learned sigmoid gain (section 1.9)
`classic_train --data data/iris.dat --layers 4,5,3 --lr 0.45 --momentum 0.9 --target-acc 0.95 --seed 1` with g++ 14:

| `--algo` | Epochs to 95 % (143/150) | Notes |
|---|---|---|
| `epoch` (plain BP) | 296 | fixed β = 1 |
| `steepness` (`--beta 1.0`) | **163** | learned output gains 2.07, 1.65, 1.40 |

The output nodes raise their gain, which steepens the sigmoid and gets them out of the flat middle region faster; the same weights with β = 1 would need larger weight values to switch as sharply. The run is part of ctest (`classic_steepness_iris`).

### Attention maps of the tiny-shakespeare model
Model B of section 6.9 (character tokenizer, RoPE, dropout 0.1; 4 layers × 4 heads) on the prompt `ROMEO: But soft, what light`:

```bash
./build/bin/lm_generate --ckpt b_char_rope_do.ckpt --prompt "ROMEO: But soft, what light" --attention-out att.json
python tools/plot_attention.py att.json docs/images/attention_map.png --layers 0,3
```

![Attention maps of layer 0 and layer 3](images/attention_map.png)

Each panel is one head; row *t* (query) shows how the token at position *t* distributes its attention over the positions *s ≤ t* (keys). Dark cells are large weights; the upper triangle is empty because of the causal mask.

- **Layer 0** heads mostly look at a few characters back: a sharp line just below the diagonal (previous character) or a jump to the last space or punctuation mark, which marks the start of the current word.
- **Layer 3** heads focus on the space (or `:`) that starts the current word, so every letter of `soft` or `light` reads the same word boundary. This is the kind of information the model needs to finish a word it has started.
- Several rows put almost all their weight on a single position. Such heads behave like a lookup of one earlier token, as described for small transformers by Elhage et al.[^elhage]

These are single examples, not a systematic analysis; other prompts and heads look different.

## 6.11 CUDA backend, step 1: linear layers with cuBLAS

Setup: Windows 11, MSVC 19.44 Release, OpenMP with 20 threads, NVIDIA RTX 2000 Ada Generation (16 GB, sm_89), CUDA 12.9, `-DNN_USE_CUDA=ON`. Both columns come from the same executable; the CPU column sets `NN_CUDA=0`. Command: `nn_bench --large`.

| Item | CPU (20 threads) | GPU (cuBLAS) | Speed-up |
|---|---|---|---|
| Linear 256×256×256 forward / backward | 50 / 26 GFLOP/s | 128 / 152 GFLOP/s | 2.5× / 5.9× |
| Linear 1024×256×1024 forward / backward | 49 / 27 GFLOP/s | 224 / 492 GFLOP/s | 4.6× / 18× |
| Linear 8192×768×768 forward / backward | 67 / 37 GFLOP/s | 395 / 548 GFLOP/s | 5.9× / 15× |
| Linear 8192×768×3072 forward / backward | 72 / 38 GFLOP/s | 526 / 1010 GFLOP/s | 7.3× / 27× |
| GPT L4 C128 T64 B8 (0.8M parameters) training | 4,452 tokens/s | 12,539 tokens/s | 2.8× |
| GPT L4 C384 T128 B16 (7.3M parameters) training | 741 tokens/s (2.76 s/step) | 3,696 tokens/s (0.55 s/step) | 5.0× |

(The linear rows and the C384 model were measured with an earlier threshold of 2^24; all their products are above it, so the default 2^22 sends the same work to the GPU. The C128 row uses the default 2^22, see the threshold table below.)

Correctness (`test_cuda`, `test_cuda_f64`): on shapes from 1×1×1 to 1024×256×384, with and without bias and `dx`, and with gradients already in `dW`/`db`, the largest difference from the CPU loops is 5% of the tolerance in float (tolerance `2e-5 · (√k + |ref|)`) and 0.1% in double (`1e-12 · ...`). A whole MiniGPT forward and backward agrees to 0.1% of the tolerance, two GPU runs give bit-identical logits and gradients, and the finite-difference gradient check of `Linear` passes on the GPU path.

Threshold. Only products with `N*I*O >= cuda_min_work()` go to the GPU. Measured with `NN_CUDA_MIN_WORK` on `nn_bench` (L4 C128):

| Threshold | Training (tokens/s) | Generation, recompute (tokens/s) | Batched generation, 8 prompts (tokens/s) |
|---|---|---|---|
| 2^18 | 13,432 | 276 | 2,878 |
| 2^20 | 12,527 | 314 | 8,528 |
| **2^22 (default)** | **12,539** | **456** | **8,651** |
| 2^24 | 10,576 | 437 | 8,771 |
| CPU only | 4,452 | 450 | 9,345 |

Generation multiplies one or a few rows at a time, so its products are small; sending them to the GPU only adds the copies. 2^22 keeps them on the CPU while training already gains 2.8×.

Interpretation:

- **The backward pass gains most** (up to 27×): it is two products, and the CPU loops reach only about half the forward speed there.
- **Copies limit the speed-up.** Tensors still live in host memory, so every product copies its operands over PCIe and back. The GPU reaches about 1 TFLOP/s on the largest backward product, far below its peak, and the whole training step gains 5×, not the 15–27× of the products alone: attention, LayerNorm, GELU, the loss and AdamW still run on the CPU (Amdahl's law). Step 2 (device-resident tensors, 6.13) and step 3 (the remaining kernels on the GPU, 6.14) address exactly these two limits: the C384 step goes from 5× to 15× and then 56× the CPU.
- **Small models do not need the GPU**, and the threshold keeps them on the CPU paths that the rest of this chapter measured. Builds without `NN_USE_CUDA` are unchanged.

## 6.12 CPU vs. CUDA on the training runs of this chapter

The settings of 6.1 (iris, stage-3 MLP), 6.3 (character MLP), 6.4 (default mini GPT) and 6.9 (tiny-shakespeare run A) were trained again with the same executables (setup as in 6.11), in three modes:

- **CPU** (`NN_CUDA=0`)
- **CUDA** with the default threshold $2^{22}$
- **CUDA all** (`NN_CUDA_MIN_WORK=0`): every product on the GPU

Run A of 6.9 has only products above the threshold, so its two CUDA modes are the same run; only one was run. Reproduce with:

```powershell
pwsh tools/run_cpu_vs_cuda.ps1 -Build build-cuda -Out build-cuda/cpu_vs_cuda -Shakespeare data/tinyshakespeare.txt
python tools/plot_cpu_vs_cuda.py build-cuda/cpu_vs_cuda docs/images
```

Time is the `elapsed_s` column of the CSV log: wall-clock seconds from the start of training, evaluations included. Process start-up and data loading are not counted.

![CPU vs. CUDA learning curves: against the step (left) and against time (right)](images/cpu_vs_cuda_curves.png)

![Wall-clock time of each run](images/cpu_vs_cuda_time.png)

| Setting | Largest product N·I·O | Mode | Final result | Difference from CPU | Time | Speed-up |
|---|---|---|---|---|---|---|
| 6.1 iris MLP 4-16-3 | 16·4·16 ≈ 1 k | CPU | train acc. 0.9867 | – | 15 ms | 1.0× |
| | | CUDA | 0.9867 | 0 | 15 ms | 1.0× |
| | | CUDA all | 0.9867 | 0 | 919 ms | **0.02×** |
| 6.3 char MLP (63k) | 64·192·256 ≈ 3.1 M | CPU | val loss 2.1296 | – | 4.6 s | 1.0× |
| | | CUDA | 2.1296 | 0 | 4.5 s | 1.0× |
| | | CUDA all | 2.1296 | 0 | 4.1 s | 1.1× |
| 6.4 mini GPT C64 (210k) | 1024·64·256 ≈ 16.8 M | CPU | val loss 2.6250 | – | 121.6 s | 1.0× |
| | | CUDA | 2.6250 | 0 | 89.0 s | 1.4× |
| | | CUDA all | 2.6250 | 0 | 89.2 s | 1.4× |
| 6.9 GPT C128 T128 (826k) | 2048·128·512 ≈ 134 M | CPU | val loss 1.7704 | – | 838.9 s | 1.0× |
| | | CUDA | 1.7704 | 0 | 406.6 s | **2.1×** |

"Difference from CPU" is the largest difference of the logged metric over all evaluations, at the 6 significant digits of the CSV log. The 6.9 CPU run reproduces run A of 6.9 (1.770).

Observations:

1. **Same curves against the step.** In the left column the curves lie on top of each other in every setting. The GPU changes only the rounding inside the products. That does not show at six digits, even after 2,000 steps of training.
2. **The gain grows with the size of the products.** iris and the character MLP stay below the threshold, so they run the CPU loops in both CUDA modes as well. The C=64 GPT gains 1.4×, and the C=128 GPT with 2,048 tokens per step gains 2.1×. In 6.9 the GPU reaches every validation loss in less than half the time (right column). This agrees with 6.11, where larger models gain more: 5× for C=384.
3. **Small products are slower on the GPU.** Sending every product of the iris MLP to the GPU makes the run 60× slower. In the time plot the GPU curve starts at about 0.3 s, the one-time start-up of the CUDA context and cuBLAS, and each product then costs more in copies and launches than its few hundred multiplications. For the character MLP the "all" mode is slightly faster (1.1×), because its largest product (about 3 M) is already close to the threshold. This is why the threshold exists. The default 2^22 sits between these cases.
4. **The remaining CPU work caps the gain.** In 6.9 the matrix products are 15–27× faster (6.11), but the whole run is only 2.1× faster. Attention over 128 positions, LayerNorm, GELU, the loss, AdamW and the copies all remain on the CPU. Steps 2 and 3 of the GPU backend target exactly this share: the same 300 steps take 19.9 s with step 2 and 5.7 s with step 3, against 127 s on the CPU (6.13, 6.14).

---

## 6.13 CUDA backend, step 2: tensors that keep a GPU copy

Step 2 (5.2, diagrams 8.21–8.24) lets a tensor keep its values in GPU memory between operations. Linear layers, the output head, LayerNorm, GELU, the residual additions and AdamW run on the GPU. Two questions follow: how much faster the GPU path got, and whether CPU-only runs got slower. Since step 2, every host access checks where the tensor's current copy lives, so the CPU path could have become slower.

Setup:

- **Machine.** Windows 11, MSVC 19.44 Release, OpenMP with 20 threads (Intel Xeon w3-2535), NVIDIA RTX 2000 Ada Generation (16 GB, sm_89), CUDA 12.9, driver 581.42.
- **Versions.** Three versions were built side by side, each as a CPU build and a CUDA build (`-DNN_USE_CUDA=ON`):
  - **step 1:** `dd26b9d`, the last commit before step 2;
  - **step 2:** `master` at `c9665fc`;
  - **step 3:** the branch of 6.14.
- **Benchmark.** Each number is the median of three `nn_bench --large` runs. The runs went one after another, alternating between the versions, so they did not compete for the machine. The spread of the CPU training numbers between repeats was up to ±9 %.

**CPU builds: no regression.**

| Item (CPU build) | step 1 | step 2 | step 3 |
|---|---|---|---|
| Linear 8192×768×3072 forward / backward | 73 / 37 GFLOP/s | 69 / 45 GFLOP/s | 71 / 44 GFLOP/s |
| GPT L4 C128 T64 B8 training | 5,060 tokens/s | 5,929 tokens/s | 5,637 tokens/s |
| GPT L4 C384 T128 B16 training | 814 tokens/s | 960 tokens/s | 981 tokens/s |
| Generation with the KV cache, 63 tokens | 2,977 tokens/s | 3,250 tokens/s | 3,203 tokens/s |
| Batched generation, 8 prompts | 9,566 tokens/s | 10,535 tokens/s | 10,573 tokens/s |
| `gpt_train` C128 T128 on tiny-shakespeare, 300 steps | 127.0 s | 123.5 s | 119.7 s |

The CPU builds of steps 2 and 3 are as fast as step 1 or slightly faster, within the spread between repeats. In 5.2's terms, the state check in `data()` and `operator[]` costs nothing measurable. The step 3 branch also reads the host pointer once per loop instead of once per element, and that does not show at this resolution either.

**CUDA builds: step 1 against step 2.** The CPU column is the CPU build of the same version.

| Item | CPU | CUDA step 1 | CUDA step 2 |
|---|---|---|---|
| Linear 256×256×256 forward / backward | 52 / 27 GFLOP/s | 119 / 146 GFLOP/s | 317 / 1,545 GFLOP/s |
| Linear 1024×256×1024 forward / backward | 63 / 32 GFLOP/s | 212 / 525 GFLOP/s | 1,643 / 5,230 GFLOP/s |
| Linear 8192×768×768 forward / backward | 75 / 37 GFLOP/s | 476 / 787 GFLOP/s | 1,532 / 5,848 GFLOP/s |
| Linear 8192×768×3072 forward / backward | 73 / 37 GFLOP/s | 688 / 1,103 GFLOP/s | 3,412 / 6,160 GFLOP/s |
| GPT L4 C128 T64 B8 training | 5,060 tokens/s | 13,063 (2.6×) | 47,877 (8.1×) |
| GPT L4 C384 T128 B16 training | 814 tokens/s (2.5 s/step) | 3,153 (3.9×) | 14,817 (15.4×, 0.14 s/step) |
| Generation with the KV cache | 2,977 tokens/s | 3,379 | 3,222 |

Same-length training runs with `gpt_train` on tiny-shakespeare. Times are `elapsed_s` of the log, evaluations included:

| Run | CPU | CUDA step 1 | CUDA step 2 |
|---|---|---|---|
| C128 T128 L4 B16, 300 steps | 127.0 s | 92.4 s | 19.9 s |
| C384 T256 L6 B16, 60 steps | 520.0 s | 213.9 s | 56.1 s |

All six runs of each setting print the same validation loss to six digits (2.36566 and 2.52416), as in 6.12.

Observations:

1. **Without the copies, a product is 3–10× faster.** In step 1 each product copied its operands to the GPU and its result back. Step 2 keeps the weights and the activations of the linear layers there, so the same cuBLAS call reaches 6.2 TFLOP/s on the largest backward product instead of 1.1. That is half the GPU's FP32 peak.
2. **The whole training step gains less than its products.** The C384 step becomes 4.7× faster than in step 1 and the C128 step 3.7×. Attention, the softmax cross-entropy, the embeddings and dropout still ran on the CPU. Their inputs were downloaded and their outputs uploaded in every block of every step. Step 3 (6.14) removes exactly this share.
3. **Generation does not change.** A decoding step multiplies one row per sequence, which stays below the threshold of 6.11, so it runs on the CPU in every version.

Reproduce with:

```powershell
git worktree add --detach ../step1 dd26b9d   # and build build-cpu, build-cuda there
build-cpu/bin/nn_bench --large --json bench_cpu.json
build-cuda/bin/nn_bench --large --json bench_cuda.json
build-cuda/bin/gpt_train --text data/tinyshakespeare.txt --block 128 --layers 4 --heads 4 --embd 128 --batch 16 --steps 300 --eval-every 100 --sample-tokens 0 --seed 1
build-cuda/bin/gpt_train --text data/tinyshakespeare.txt --block 256 --layers 6 --heads 6 --embd 384 --batch 16 --steps 60 --eval-every 30 --sample-tokens 0 --seed 1
```

---

## 6.14 CUDA backend, step 3: every activation of a training step on the GPU

Step 3 moves the rest of a GPT training step to the GPU, as kernels in `src/cuda_kernels.cu`:

- attention: RoPE, the scores, the causal softmax, attention dropout, the weighted sum and the backward pass of all of them;
- the embedding lookup and its accumulating backward pass;
- the softmax cross-entropy, including the loss mask of chat training (`kIgnore` rows give no loss and no gradient);
- dropout.

None of them uses atomics, and every reduction runs in a fixed order. Per step only the token ids and the targets go up (plain integer arrays) and the per-row losses come down.

`test_cuda` counts the tensor copies of a `MiniGPT` training run: steps 2–5 make **none**. The first step uploads the initial weights. Setup and versions as in 6.13.

**Correctness** (`test_cuda`, float; `test_cuda_f64` also gradient-checks attention with RoPE and the whole `MiniGPT` on the GPU):

| Kernel | Largest difference from the CPU loop |
|---|---|
| Attention y, weights, dx, parameter gradients (with and without RoPE) | ≤ 0.2 % of the tolerance |
| Embedding lookup and gradient (repeated ids) | exact |
| Softmax cross-entropy probabilities and gradient (every 7th row ignored) | ≤ 0.2 % of the tolerance |
| AdamW, 5 training steps of a whole MiniGPT, all parameters | 1.2·10⁻⁵ |
| Dropout mask, p = 0.3, 64,000 elements | kept 0.697 (expected 0.700); same mask in backward; bit-identical between runs |

Dropout masks come from a hash of (seed, element). The seed is drawn from the training generator, so runs are reproducible and resumable on the GPU. The masks are not the CPU's masks, so a run with dropout is compared with the CPU by statistics, not element by element.

**Speed** (CUDA builds; CPU = CPU build of the same version):

| Item | CPU | CUDA step 2 | CUDA step 3 |
|---|---|---|---|
| GPT L4 C128 T64 B8 training | 5,637 tokens/s | 47,877 (10.7 ms/step) | **123,400 (4.1 ms/step)**, 22× the CPU |
| GPT L4 C384 T128 B16 training | 981 tokens/s | 14,817 (138 ms/step) | **54,910 (37 ms/step)**, 56× the CPU |
| `gpt_train` C128 T128, 300 steps (6.13) | 119.7 s | 19.9 s | **5.7 s** |
| `gpt_train` C384 T256 L6, 60 steps (6.13) | 507.3 s | 56.1 s | **12.5 s** |
| Generation, recompute (63 tokens) | 480 tokens/s | 476 | 1,242 |
| Generation with the KV cache | 3,203 tokens/s | 3,222 | 3,313 |
| Batched generation, 8 prompts | 10,573 tokens/s | 10,775 | 11,140 |

The 300-step and 60-step runs print the same validation loss to six digits in all versions and builds (2.36566 and 2.52416).

**GPT-2 small (124 M) fine-tuning**, the runs of 6.21: `gpt_train --init-from gpt2.ckpt --text data/tinyshakespeare.txt`, 8 steps each. About 5 GB of the GPU's memory was used by other programs.

| Batch × window | CUDA step 2 | CUDA step 3 | Speed-up |
|---|---|---|---|
| 4 × 256 | 669 tokens/s | 3,537 tokens/s | 5.3× |
| 8 × 512 | 592 tokens/s | 3,433 tokens/s | 5.8× |
| 2 × 1,024 | 194 tokens/s | 2,168 tokens/s | **11.2×** |

The losses agree to 4 significant digits. For example, the train loss at step 8 with 4 × 256 is 3.83914 in step 2 and 3.83922 in step 3. The GPU's softmax over 50,257 tokens and its attention sum in a different order than the CPU loops.

Observations:

1. **The GPU now does the whole step.** The C384 step runs 3.7× faster than in step 2, and 56× faster than the CPU instead of 15×. The gain is largest where step 2 left the most work on the CPU: in GPT-2 with 1,024 positions, attention (O(T²) per sequence) and the softmax over 50,257 tokens dominated the step. They now run on the GPU, and the window no longer costs 3× per token: 2,168 tokens/s at 1,024 against 3,537 at 256.
2. **The 300 steps of 6.12's C128 run take 5.7 s instead of 127 s on the CPU.** At this size, start-up and evaluations are a visible part of the time.
3. **Generation needed a placement fix.** After training on the GPU, the embedding table lives only there. A one-token decoding step then read it there and put its row on the GPU. The cached attention runs on the CPU (generation keeps its KV cache in host memory), so that row moved between host and GPU in every layer. KV-cache generation fell from 3,222 to 1,431 tokens/s. Decoding steps below the GPU threshold now read the tables once on the host, and generation is back at step 2's speed. Recomputing the whole window (no cache) is a forward pass of a training step, so it gains 2.6×.
4. **What still runs on the CPU:** generation with the KV cache, SGD, the classic network and `MSELoss`. A GPU KV cache would be the next step for fast generation from large models.

Reproduce the GPT-2 rows with (checkpoint of 6.18):

```powershell
build-cuda/bin/gpt_train --init-from gpt2.ckpt --text data/tinyshakespeare.txt --batch 2 --block 1024 --steps 8 --eval-every 8 --eval-batches 2 --lr 3e-5 --warmup 2 --sample-tokens 0 --seed 1
```

---

## 6.15 Chat fine-tuning on synthetic instruction tasks (M6 step 1)

One model learns six tasks; the instruction word in the request selects the processing (section 4.19, `chat_tasks`):

| Task | Request | Answer |
|---|---|---|
| reverse | `reverse: ayikd` | `dkiya` |
| sort | `sort: reykt` | `ekrty` |
| upper | `upper: dalfghux` | `DALFGHUX` |
| add | `add: 37 26` | `63` |
| count | `count a: cee` | `0` |
| second | `second: yqa mbj vnc` | `mbj` |

Letter strings have 3–8 letters (a–z; a–e for count). Every (task, request) pair occurs once over the three files, so validation and test requests are unseen in training.

**Setup.** Windows 11, 20 logical cores, MSVC 19.44 (Visual Studio 17 2022, `/O2`, OpenMP), CPU build, 20 threads, float32. Another training process shared the CPU during the runs, so the throughput (≈ 4,850 tokens/s) is a lower bound. Model: 4 layers, C = 128, 4 heads, context 32, learned positions, untied, no dropout: 814,848 parameters, vocabulary 65 characters + 3 chat tokens. Batch 64 conversations (2,048 positions, about 15 % of them trained answer tokens), AdamW, peak learning rate 10⁻³ with 300 warmup steps and cosine decay to 10⁻⁴, seed 1.

```bash
chat_tasks --out tasks --train 40000 --val 600 --test 1200
gpt_train --chat tasks_train.jsonl --chat-val tasks_val.jsonl --block 32 --layers 4 --heads 4 --embd 128 \
    --batch 64 --steps 10000 --lr 0.001 --warmup 300 --eval-every 500 --eval-answers 0 --save chat.ckpt
lm_chat --ckpt chat.ckpt --eval tasks_test.jsonl
```

**Results** (exact match of the greedy answer, best checkpoint by validation loss on answer tokens):

| Run | Train conversations | Steps | Val loss (answers) | add | sort | count | reverse | second | upper | **All** |
|---|---|---|---|---|---|---|---|---|---|---|
| 1, validation (500) | 20,000 | 4,000 | 0.0320 | 0.855 | 0.869 | 0.988 | 1.000 | 1.000 | 0.988 | **0.950** |
| 1, test (1,000) | 20,000 | 4,000 | | 0.892 | 0.916 | 0.982 | 1.000 | 0.994 | 1.000 | **0.964** |
| 2, validation (600) | 40,000 | 10,000 | 0.0024 | 1.000 | 0.990 | 1.000 | 1.000 | 1.000 | 1.000 | **0.998** |
| 2, test (1,200) | 40,000 | 10,000 | | 1.000 | 1.000 | 0.995 | 1.000 | 1.000 | 1.000 | **0.999** |

Run 1 and run 2 use different files from the same generator (different sizes), so their test sets differ. Run 2 took 71 minutes.

**Observations**

1. **The instruction word chooses the processing.** The same weights reverse, sort, add or count depending on the first word of the request, and they stop with `<|end|>` after the answer. Run 2 meets the exit of M6 step 1 (≥ 95 % on every task): its only test error is `count c: ccccedd` → 5 instead of 4.
2. **The errors of run 1 were undertraining, not capacity.** Its add errors were off by ten exactly where a carry occurs (`add: 9 63` → 62, `add: 65 94` → 169), and its sort errors miscounted repeated letters (`sort: vpuvvp` → `pppuvv`). The validation loss was still falling at step 4,000. Twice the data and 2.5× the steps with the same model removed both kinds of error.
3. **The two hard tasks need the whole input before the first output.** reverse and upper copy one input position per output step, which attention learns early. Sorting and adding with carry must look at several positions at once for every output character; they converge last.
4. **One answer of run 1 did not stop** (`sort: eacff` → a 64-character loop): the stop is learned like any other token. In run 2 every answer ended with `<|end|>`.

### Loss mask vs. training on every token (`--loss-on all`)

Run 3 repeats run 2 with the same files, model, seed and schedule, but trains every next token of the row (requests and role tokens too; padding stays ignored). That is 781,284 trained targets per pass over the data instead of 193,638. Both runs are scored on the same numbers: the validation loss on answer tokens only, and exact match.

| Step | 500 | 1,000 | 2,000 | 4,000 | 5,000 | 7,000 | 8,000 | 10,000 |
|---|---|---|---|---|---|---|---|---|
| Run 2, loss on answers | 0.518 | 0.389 | 0.231 | 0.061 | 0.042 | 0.022 | 0.0033 | **0.0024** |
| Run 3, loss on all tokens | 1.572 | 0.778 | 0.237 | 0.085 | 0.032 | 0.010 | 0.0069 | **0.0026** |

(validation loss on answer tokens, nats per token)

| Run | Validation (600) | Test (1,200) | Test errors |
|---|---|---|---|
| 2, loss on answers | 0.998 | **0.9992** | `count c: ccccedd` → 5 |
| 3, loss on all tokens | 1.000 | **0.9975** | `add: 25 5` → 20, `add: 17 3` → 10, `sort: deejde` → `ddeejj` |

5. **The mask makes the answers learn faster at the start.** At step 500 the masked run is three times lower (0.52 vs. 1.57), and at step 1,000 two times. Without the mask, most of each gradient comes from predicting the requests: random letter strings that carry no information to learn, plus the instruction words, which are learned quickly.
6. **After enough steps the difference disappears on this task.** From step 2,000 on the curves cross several times, and at step 10,000 they end within 0.0002 of each other. One versus three test errors out of 1,200 is not a significant difference. The requests here are short and random, so predicting them costs little capacity once the answers are learned. The mask matters more when prompts are long and predictable (documents, conversation history), because then they dominate the gradient for the whole run; it also keeps the model from learning to write requests in place of answers.

## 6.16 Exact held-out loss with `lm_eval`

`lm_eval` (section 5.4) scores every token of the validation split once. The training programs report an estimate instead: the mean over 8 fixed random batches, and the saved checkpoint is the one with the lowest estimate. On the checkpoints of chapter 6.12 the two differ by up to 0.06 nats.

Setup: Windows 11, MSVC 19.44, CPU build with OpenMP (20 threads). Checkpoints: the CPU runs of chapter 6.12 (settings of 6.3, 6.4 and run A of 6.9), validation split `--val-fraction 0.1`, windows without overlap.

| Checkpoint | Saved at step | Training estimate | `lm_eval` exact | Perplexity | Bits per char | Tokens scored |
|---|---|---|---|---|---|---|
| char MLP, sample text (6.3) | 1,250 | 1.8984 | **1.9587** | 7.09 | 2.826 | 928 |
| GPT 210k, sample text (6.4) | 900 | 1.9266 | **1.9104** | 6.76 | 2.756 | 928 |
| GPT 826k, tiny-shakespeare (6.9 run A) | 2,000 | 1.7704 | **1.8037** | 6.07 | 2.602 | 111,538 |

(loss in nats per character; all three use the character tokenizer, so bits per character = bits per token)

Longer context for every token (tiny-shakespeare checkpoint, context 128):

| `--stride` | Context per scored token | Loss | Bits per char | Time |
|---|---|---|---|---|
| 128 (default) | 0–127 | 1.8037 | 2.602 | 10.0 s |
| 64 | 64–127 (first window: 0–127) | **1.7851** | 2.575 | 15.7 s |
| 32 | 96–127 | 1.7863 | 2.577 | 31.3 s |
| 16 | 112–127 | 1.7889 | 2.581 | 66.1 s |

Observations:

1. **The training estimate is good for watching a run, not for comparing checkpoints.** It covers 8 batches of windows, a few percent of the tiny-shakespeare split. The best-checkpoint rule then picks the lowest of these noisy values, which favours an estimate that came out low. On the 928-token split of the sample text the estimate is off by 0.06 in one direction for the char MLP and 0.02 in the other for the GPT.
2. **Context up to about 64 characters helps; more does not.** Giving every Shakespeare token at least 64 characters of context lowers the loss by 0.019 nats (1 %). Strides 32 and 16 give still longer contexts but do not lower it further (+0.001 and +0.004).
3. **The overfitted sample GPT gets worse with full context.** With `--stride 1` (63 tokens of context for nearly every token) it scores 1.9741 instead of 1.9104. The model is overfitted (6.4); this was not examined further.
4. `lm_eval` scores the tiny-shakespeare split at about 11,000 tokens per second with the default stride on the CPU, and at about 45,000 (2.5 s) with the CUDA build on the RTX 2000 Ada of 6.11, with the same loss to the printed four digits. The cost grows with context/stride, because every window is a full forward pass.


## 6.17 Byte-level BPE on tiny-shakespeare

With the same vocabulary of 512 tokens, the GPT-2-style byte-level BPE (section 3.3) gives a 2.1 % lower loss per character than the character BPE of run C, although its tokens are shorter. Its tokenizer also trains almost 50× faster at 2,048 tokens (0.16 s against 7.66 s).

Setup: Windows 11, MSVC 19.44, CPU build with OpenMP (20 threads), tiny-shakespeare (1,115,394 characters). Model and schedule of run C in 6.9: block 128, 4 layers, 4 heads, C = 128, RoPE, dropout 0.1, batch 16, 2,000 steps, lr 1e-3, seed 1. Run C was trained again with this build and gave the same validation loss as in 6.9 (3.5502 per token).

**Tokenizer training** (`gpt_train` prints the time):

| Tokenizer | Vocabulary | Training time | Characters per token |
|---|---|---|---|
| `bpe` (characters, dense pair table) | 512 | 0.58 s | 2.217 |
| `bpe` | 2,048 | 7.66 s | 3.188 |
| `bytebpe` (bytes, GPT-2 pre-splitting, incremental) | 512 | 0.14 s | 1.939 |
| `bytebpe` | 2,048 | 0.16 s | 2.871 |
| `bytebpe` | 8,192 | 0.18 s | 3.515 |

**Training runs** (exact values from `lm_eval` on the last 100,000 characters of the file, which lie in the validation part of both runs; `--stride 64`):

| Run | Tokenizer | Parameters | Training estimate per char | **`lm_eval` bits per char** | `lm_eval` nats per char | Train/val gap per char | Time |
|---|---|---|---|---|---|---|---|
| C | `bpe` 512 | 924,416 | 1.601 | 2.329 | 1.614 | 0.20 | 19.2 min |
| D | `bytebpe` 512 | 924,416 | 1.540 | **2.281** | **1.581** | 0.14 | 19.7 min |

(Training estimate per char = best validation loss per token ÷ characters per token of the whole text, as printed by `gpt_train`. Without overlap, `lm_eval` gives 2.342 and 2.294 bits per character.)

Samples of run D (`--prompt ROMEO: --temperature 0.8`): `ROMEO:` / `Pleeper, sir, they are good offend it were` / `...` / `Come, and every such a king better'd upon,` / `Lance her fairly; and I will reforce the much,`

Observations:

1. **Byte-level BPE wins although it sees less text.** At 1.94 characters per token, run D processed about 7.9 M characters in 2,000 steps against 9.1 M for run C, and its 128-token context covers about 250 characters instead of 280. It still ends 0.049 bits per character lower. Pre-splitting keeps every token inside a word, a number or a run of punctuation, and a word with its leading space is always the same token sequence.
2. **Less overfitting.** The train/validation gap per character is 0.14 for run D and 0.20 for run C.
3. **The 256 byte ids cost vocabulary.** Tiny-shakespeare uses 65 distinct characters, so 191 of the 256 base ids never occur, and run D has 256 merges against 447 for run C. That is why its tokens are shorter at the same vocabulary size; on text with many scripts (Korean, for example) the byte base is what makes every character encodable at all.
4. **Training cost no longer grows with the vocabulary.** The character BPE recounts a dense V × V table for every merge, so 2,048 tokens take 13× longer than 512. The incremental byte-level trainer spends most of its time splitting the text and stays below 0.2 s up to 8,192 tokens.


## 6.18 GPT-2 small in the engine (M6 step 3, import)

OpenAI's GPT-2 small (124,439,808 parameters) runs in `MiniGPT` unchanged: `gpt2_import` converts the published files (section 5.4), and the C++ model gives the same tokens, the same loss and the same greedy text as Hugging Face transformers.

Setup: Windows 11, MSVC 19.44; CPU build with OpenMP (20 threads) and CUDA build (RTX 2000 Ada). Files from `openai-community/gpt2` (model.safetensors 548 MB, vocab.json, merges.txt); reference: transformers 4.57.6 with PyTorch 2.6.0 (`tools/gpt2_reference.py`, same files, no download). Conversion takes about 3 minutes and writes a 498 MB checkpoint.

**Agreement with the reference:**

| Check | Text | NN_Analysis | transformers |
|---|---|---|---|
| Token ids (`lm_eval --dump-tokens`) | tiny-shakespeare, 1,115,394 characters | 338,025 tokens | identical |
| Token ids | Korean, emoji, accents, tabs, CRLF, NBSP (2,200 tokens) | | identical |
| Loss, every token after the first | `data/sample.txt` (2,009 tokens, one window) | 3.0742 nats/token, CPU and CUDA | 3.0742 |
| Loss | Korean/emoji text, first 300 tokens | 2.5657 | 2.5657 |
| Greedy text, 30 tokens | "The capital of France is" | "… the capital of the French Republic, and the capital of the French Republic is …" | the same text |

**Zero-shot on tiny-shakespeare** (the last 100,000 characters, as in 6.17; GPT-2 never trained on this split, but Shakespeare was surely in its web data):

| Model | Parameters | Characters per token | **`lm_eval` bits per char** |
|---|---|---|---|
| GPT-2 small, windows of 1,024 without overlap | 124 M | 3.094 | **1.870** |
| GPT-2 small, `--stride 512` | 124 M | 3.094 | **1.819** |
| Run D of 6.17 (byte-level BPE 512, trained on Shakespeare), `--stride 64` | 0.92 M | 1.897 | 2.281 |

Observations:

1. **The import is exact.** Token ids and losses agree to the last printed digit on both builds, so the byte table, the merge order, the pre-splitting, the transposed Conv1D matrices and the q | k | v layout are all right. Nothing in `MiniGPT` had to change: learned positions, tied weights, biases, GELU (tanh) and LayerNorm eps 1e-5 were already GPT-2's.
2. **A pre-trained model is far ahead of the small trained ones.** Without seeing a single step of this training text, GPT-2 is 0.41 bits per character better than the best model trained here on it. That gap is why ROADMAP M6 step 3 fine-tunes GPT-2 rather than training an assistant from scratch on this PC.
3. **Its tokens are long.** GPT-2's 50,257 tokens cover 3.09 characters each on Shakespeare's English, against 1.90 for the 512-token byte-level vocabulary, so 1,024 tokens of context see about 3,200 characters.
4. **Speed.** Scoring 32,323 tokens took 299 s on the CPU (108 tokens/s in windows of 1,024). Generation with the KV cache runs at interactive speed on both builds; a per-token measurement belongs to M1/M2.


## 6.19 Top-p (nucleus) sampling on GPT-2

Nucleus sampling with p = 0.9 writes text whose perplexity under GPT-2 (21.5) is close to that of human text (21.6 on `data/sample.txt`, 6.18), without the loops of greedy decoding and with fewer odd tokens than plain sampling. This is the finding of Holtzman et al.[^holtzman], reproduced in this engine.

Setup: GPT-2 small imported with `gpt2_import` (6.18), CPU build. Prompt `In a shocking finding, scientists discovered a herd of unicorns living in a remote valley.` (from the GPT-2 report), 200 new tokens, seeds 1–8 per setting (`lm_generate --tokens 200 --seed N`). Measured on the 8 continuations together: the share of word 4-grams that already occurred earlier in the same continuation (loops), the share of distinct word bigrams (variety), and the perplexity GPT-2 itself gives the generated text (`lm_eval` on the 8 texts with their prompt).

| Setting | Repeated 4-grams | Distinct bigrams | Perplexity of the text |
|---|---|---|---|
| greedy (`--top-k 1`) | 61.7 % | 4.1 % (8 identical texts) | 1.24 |
| `--temperature 0.7 --top-p 0.9` | 3.4 % | 66.4 % | 6.27 |
| `--temperature 1 --top-k 40` | 0.6 % | 79.0 % | 10.96 |
| **`--temperature 1 --top-p 0.9`** | 0.4 % | 88.6 % | **21.48** |
| `--temperature 1 --top-p 0.95` | 1.5 % | 88.7 % | 23.61 |
| `--temperature 1` (plain sampling) | 0.0 % | 93.2 % | 35.69 |
| reference: human text (`data/sample.txt`) | | | 21.63 |

Observations:

1. **Greedy decoding loops.** Its first continuation repeats one sentence ("The researchers found that the animals were able to survive in a climate that was warmer than the average for the region.") again and again; 62 % of its 4-grams are repeats. Every seed gives the same text, because nothing is random.
2. **Plain sampling is too surprising.** With the whole vocabulary allowed, the long tail of unlikely tokens is drawn often enough to derail sentences ("take off waded and wind their tails through a rocky rock scare style"); its perplexity is 35.7, far above human text.
3. **Top-p lands between them, close to human text.** p = 0.9 cuts the tail where the model is confident and keeps many candidates where it is not. Its perplexity (21.5) is next to that of real text (21.6), with almost no repetition.
4. **Top-k with a fixed k is less adaptive.** k = 40 also avoids loops, but its texts are more predictable (perplexity 11.0, fewer distinct bigrams): 40 candidates are too many after some tokens and too few after others.
5. **Lower temperature and top-p combine.** τ = 0.7 with p = 0.9 is safer and plainer (perplexity 6.3) and starts to repeat (3.4 %).

One prompt and 8 samples per setting are a small test; the numbers show the direction, not a benchmark. Human text here is this repository's sample text, not the same topic.


## 6.20 Batched prefill

Packing all prompts of a batch into one pass, and running the head only on the last row of each prompt, prefills 8 GPT-2 prompts (1,508 tokens) in 4.7 s instead of 8.9 s, with the same output.

Setup: Windows 11, MSVC 19.44, CPU build with OpenMP (20 threads), no GPU.

**Small GPT (`nn_bench`, L4 C128 T64, 818k parameters).** 8 prompts of 16 to 32 tokens (189 tokens), each time the cache is filled from scratch:

| Prefill of 8 prompts | Tokens/s |
|---|---|
| one by one (`begin_generation` per prompt) | 9,250 |
| packed (`begin_generation_batch`) | 17,652 (1.9×) |

Both rows already run the head on the last row only, so this ratio is the effect of packing alone: one matrix product over 189 rows instead of 8 products over 16–32 rows each.

**GPT-2 small (124 M, 6.18).** `lm_generate --prompts` with 8 tiny-shakespeare passages of 93 to 286 GPT-2 tokens (1,508 tokens together), `--tokens 1 --top-k 1`. Wall-clock time of the whole program, mean of the 2nd and 3rd runs (the 1st run of each binary was much slower, 108–138 s, while Windows read the 498 MB checkpoint and the new executable for the first time):

| Build | Whole run | Loading only (`--prompts a`) | Prefill (difference) |
|---|---|---|---|
| before (master, one prompt at a time, head on every row) | 17.9 s | 9.0 s | 8.9 s (170 tokens/s) |
| after (packed, head on the last rows) | 13.5 s | 8.8 s | 4.7 s (320 tokens/s) |

The 20 generated tokens of every prompt are identical before and after (`--tokens 20`, byte-for-byte equal output). Here both changes act together. The head alone used to cost $2 \cdot 1{,}508 \cdot 768 \cdot 50{,}257 \approx 116$ GFLOP, about a third of the whole prefill next to the 12 blocks ($2 \cdot 1{,}508 \cdot 85$ M ≈ 256 GFLOP); now it runs on 8 rows instead of 1,508.

Reproduce: `nn_bench` (lines `prefill 8 prompts`) and the `lm_generate` command above with the GPT-2 checkpoint of 6.18.


## 6.21 Fine-tuning GPT-2 small in the engine

GPT-2 small (124 M) trains in this engine on one 16 GB laptop GPU: 300 steps of continued pre-training on tiny-shakespeare (307,200 tokens, 12.5 minutes) lower the exact held-out loss from 1.870 to **1.538 bits per character**. Run D of 6.17, trained from scratch, reached 2.281. This is a feasibility check for ROADMAP M6 step 3, not a tuned run.

Setup: Windows 11, MSVC 19.44, NVIDIA RTX 2000 Ada (16 GB, of which other programs used 8.3–8.6 GB before each run), CPU with 20 threads. The model is the checkpoint of 6.18 (`gpt2_import`). `gpt_train --init-from gpt2.ckpt --text data/tinyshakespeare.txt` with `--block N`, which with `--init-from` sets only the training window: the model keeps its 1,024 positions. AdamW (β₂ 0.95, weight decay 0.1), gradient clipping 1.0. Peak host memory is the process working set; GPU memory is the rise of `nvidia-smi`'s used memory during the run.

**Speed and memory** (a few steps each):

| Build | Batch × window | Tokens per step | Tokens/s | Host memory | GPU memory |
|---|---|---|---|---|---|
| CPU | 4 × 256 | 1,024 | 36 | 3.7 GB | – |
| CUDA | 4 × 256 | 1,024 | 618 | 3.6 GB | +2.8 GB |
| CUDA | 8 × 512 | 4,096 | 466 | 6.1 GB | +5.7 GB |
| CUDA | 2 × 1,024 | 2,048 | 191 | 4.9 GB | +3.8 GB |

The CPU and CUDA runs of 4 × 256 print the same losses to 4 decimals over 5 steps (train 4.4543 → 3.8435, val 4.2186 → 3.7339).

**A short fine-tune** (CUDA, 4 × 256, 300 steps, learning rate 3·10⁻⁵ with 20 warmup steps and cosine decay; loss in nats per token on 16 random batches of each split):

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| train | 4.409 | 3.613 | 3.498 | 3.447 | 3.409 | 3.388 | 3.382 |
| val | 4.303 | 3.542 | 3.481 | 3.452 | 3.442 | 3.431 | 3.426 |

Exact loss on the last 100,000 characters (validation part, `lm_eval`, windows of 1,024 without overlap, as in 6.18):

| Model | Loss (nats/token) | Perplexity | Bits per character |
|---|---|---|---|
| GPT-2 small, zero-shot (6.18) | 4.010 | 55.1 | 1.870 |
| **GPT-2 small, 300 steps on tiny-shakespeare** | **3.298** | **27.1** | **1.538** |
| run D of 6.17 (0.92 M, from scratch, 2,000 steps; its own tokens, `--stride 64`) | – | – | 2.281 |

Sample (`--prompt ROMEO: --temperature 0.8 --top-p 0.9`): `CLIFFORD:` / `I'll do so, sir;` / `DUKE VINCENTIO:` / `Sir, do you mind me, and I will go, sir?` / `ROMEO:` / `I'll be in my chamber.` The model writes the play format: speaker names in capitals, then short lines.

Observations:

1. **Full fine-tuning fits.** Weights, gradients and two AdamW moments are 4 × 124 M floats ≈ 2 GB; with a training window of 256 the whole run needs 3.6 GB of host memory and 2.8 GB on the GPU.
2. **The loss falls quickly.** Most of the gain comes in the first 50 steps (val 4.30 → 3.54): the model already knows English and only has to learn the style and the format of the text.
3. **Longer windows are slower per token.** 618 tokens/s at 256 positions, 466 at 512, 191 at 1,024. The matrix products run on the GPU, but attention (O(T²) per sequence), the softmax over 50,257 tokens and AdamW still run on the CPU, and the activations cross the bus every step. This was the work of M2: with CUDA step 3 the same runs reach 3,537, 3,433 and 2,168 tokens/s (6.14).
4. **`lm_eval` used to need far more memory than the model.** With 16 windows of 1,024 tokens per forward pass it kept 16 × 1,024 × 50,257 logits (3.3 GB, on the host and on the GPU), every layer's attention weights (16 × 12 × 1,024² floats, 0.8 GB per layer) and the activations: 13.7 GB of host memory and 10.7 GB on the GPU. With other programs on the GPU it stopped with `bad allocation`. `lm_eval` now lowers the batch until one pass fits `--max-memory` (2 GiB by default, one GPT-2 window): 2.2 GB host and 1.9 GB GPU, 554 tokens/s instead of 337, the same 1.8697 bits per character. Larger batches were not faster for GPT-2 (CUDA: 551 tokens/s with 1 window, 253 with 16; CPU: 144 and 110).

What this means for M6 step 3: SFT of GPT-2 on the chat tasks (`--init-from` adds the chat tokens, 4.19) can start now with windows of 256 tokens. Full 1,024-token windows at a useful speed need M2.

Reproduce: `gpt_train --init-from gpt2.ckpt --text data/tinyshakespeare.txt --block 256 --batch 4 --steps 300 --warmup 20 --lr 3e-5 --eval-every 50 --eval-batches 16` (CUDA build), then `lm_eval --ckpt gpt.ckpt --text <last 100,000 characters>`.


## 6.22 Chat fine-tuning (SFT) of GPT-2 small on the synthetic tasks

On the six tasks of 6.15, GPT-2 small (124 M) answers **79.5 %** of the test requests exactly after 2,000 steps, against **99.9 %** for the 0.81 M character model of run 2. It learns the tasks that work on whole tokens (count, second, add) but stays near 50 % on reverse and sort, which work on single letters that GPT-2's tokens hide. A pre-trained model is not better at everything: the tokenizer decides which tasks are easy.

Setup: the files of run 2 (`chat_tasks --out tasks --train 40000 --val 600 --test 1200`, seed 1), the checkpoint of 6.18, CUDA build on the machine of 6.21. `gpt_train --init-from gpt2.ckpt --chat tasks_train.jsonl --chat-val tasks_val.jsonl --block 32 --batch 64 --steps 2000 --warmup 100` adds the three chat tokens to GPT-2's vocabulary (50,260 tokens, 4.19) and trains on the answer tokens only. No request was cut at 33 tokens; GPT-2's tokens cover 1.89 characters each on these files. Test: `lm_chat --eval tasks_test.jsonl` with the best checkpoint by validation loss.

| Run | Learning rate | Val loss at 250 / 1,000 / 2,000 | add | count | reverse | second | sort | upper | **Test (1,200)** |
|---|---|---|---|---|---|---|---|---|---|
| GPT-2 A | 1·10⁻⁴ | 1.339 / 0.753 / 0.584 | 0.520 | 0.990 | 0.530 | 0.960 | 0.495 | 0.875 | **0.728** |
| GPT-2 B | 3·10⁻⁴ | 1.297 / 0.757 / 0.554 (best 0.538 at 1,750) | 0.935 | 0.975 | 0.545 | 0.970 | 0.515 | 0.830 | **0.795** |
| run 2 of 6.15 (0.81 M, characters, 10,000 steps) | 1·10⁻³ | | 1.000 | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | **0.999** |

GPT-2 trained at about 1,600 tokens/s (2,048 tokens per step), 46–48 minutes per run; 4.0 GB host memory, +6.3 GB on the GPU. The validation losses are per GPT-2 token and per character for run 2, so only the exact-match columns compare across models.

**How GPT-2 sees the requests** (its own tokens, `|` between them):

| Text | GPT-2 tokens |
|---|---|
| `reverse: dyfvbk` → `kbvfyd` | `reverse` `:` ` dy` `f` `v` `b` `k` → `kb` `v` `f` `yd` |
| `sort: reykt` → `ekrty` | `sort` `:` ` re` `y` `kt` → `ek` `r` `ty` |
| `upper: dalfghux` → `DALFGHUX` | `upper` `:` ` d` `alf` `gh` `ux` → `D` `AL` `F` `GH` `UX` |
| `add: 37 26` → `63` | `add` `:` ` 37` ` 26` → `63` |

Observations:

1. **The tokenizer decides the difficulty.** For reverse and sort the answer is cut into different pieces than the request (` dy` | `f` … → `kb` | … | `yd`), so the model must know the letters inside every token and spell a new split. The character model sees one letter per token, and for it reversing is copying positions. count and second leave tokens whole or need one decision per answer, and GPT-2 learns them at once (97–99 %).
2. **It is not under-training.** Three times the learning rate raised add from 52 % to 94 % but left reverse (53 → 55 %) and sort (50 → 52 %) where they were, while the gap between training loss (0.12) and validation loss (0.55) widened: the model starts to memorize the training requests instead.
3. **Every new chat token starts far off.** The step-0 loss is 20.4 nats, almost twice ln V = 10.8: the rows of `<|end|>` and the role tokens are small random vectors, and the tied head gives `<|end|>` a very low probability. In a trial run with 20 warmup steps it fell to 2.3 within 50 steps.
4. **What it learns does not transfer to real text.** Model A on requests outside the training distribution: `upper: hello` → `MYO`, `reverse: hello` → `yoh`, `add: 12 30` → `46`, `What is the capital of France?` → `PR`. The training requests are random letter strings; real words are single GPT-2 tokens the model never saw in this format. Some test answers contain `<|assistant|>` (`reverse: gro` → `<|assistant|>oro`, `sort: jehviv` → `e<|assistant|>ehivvz`), a role token it should never produce.

For the assistant plan this means: GPT-2 SFT needs natural-language requests and answers, which is what its pre-training knows. Letter-level synthetic tasks measure the tokenizer more than the model. The next SFT data (M6 step 3) should come from the target domain, as `docs/assistant_plan.md` asks.

Reproduce: the commands above, then `lm_chat --ckpt gpt.ckpt --eval tasks_test.jsonl` (CUDA build, about 1 minute for the 1,200 test requests).


## 6.23 Chat fine-tuning (SFT) of GPT-2 small on human-written instructions

After 1,250 steps on 10,000 human-written instructions, GPT-2 small answers in the expected form: it stops after the answer, lists when asked for a list and labels each item when asked to classify. Before, it only repeated the question. The facts in the answers are often wrong, because SFT shapes the answer but adds little knowledge to a 124 M model. This is the result 6.22 pointed to: natural-language data works with what pre-training knows.

**Data.** databricks-dolly-15k[^dolly] has 15,011 instructions with answers written by people, in eight categories: open and closed QA, classification, brainstorming, information extraction, summarization and creative writing. `tools/dolly_to_chat.py` turns each record into one conversation. The user message is the instruction, followed by the context passage when there is one, and the assistant message is the answer. It keeps the 10,999 records with at most 900 characters, so that they fit a 256-token window; only 8 training rows are cut. A seeded shuffle splits them into 9,999 training, 500 validation and 500 test conversations. On average a conversation has 357 characters, and GPT-2's tokens cover 4.3 characters each. The data is CC BY-SA 3.0 and is not in this repository.

**Run.** On the CUDA build, `gpt_train --init-from gpt2.ckpt --chat dolly_train.jsonl --chat-val dolly_val.jsonl --block 256 --batch 8 --steps 2000 --lr 1e-4 --warmup 100 --eval-every 250 --eval-batches 16`. A step is 8 conversations of up to 257 tokens, so 2,000 steps are 1.6 epochs. Training ran at 855 tokens/s (padding included) and took 86 minutes. It used about 4 GB of GPU memory.

| Step | 0 | 250 | 500 | 750 | 1,000 | **1,250** | 1,500 | 1,750 | 2,000 |
|---|---|---|---|---|---|---|---|---|---|
| Train loss (nats per answer token) | 24.87 | 2.675 | 2.411 | 2.335 | 2.225 | 2.094 | 2.016 | 1.972 | 1.938 |
| Validation loss (128 conversations) | 24.99 | 2.648 | 2.579 | 2.558 | 2.546 | **2.538** | 2.548 | 2.548 | 2.550 |

The best validation loss comes after 1,250 steps, which is one epoch, and the checkpoint is saved there. On all 500 test conversations it scores **2.654 nats per answer token**, a perplexity of 14.2. GPT-2 before SFT scores 24.98, but that number is not a fair baseline: the new chat tokens start as random vectors (observation 3 of 6.22). Exact match is 1.0 % (5 / 500). It means little for free-form answers, but it shows the template: the five exact answers are short classifications and one-sentence facts.

**Before and after.** GPT-2 before SFT gets the prompt `Question: … \nAnswer:` and greedy decoding. The SFT model gets the chat request through `lm_chat --ask` and greedy decoding.

| Request | GPT-2 before SFT | After SFT |
|---|---|---|
| What is the capital of France? | The capital of France is the capital of France. (repeated) | The capital of France is Paris. |
| Give me three tips for staying focused while studying. | 1. Don't be afraid to ask questions. (the same line five times) | 1. Get a good sleep. 2. Get a good workout. 3. Get a good workout plan. |
| Why is the sky blue? | Because the sky is blue. (repeated) | The sky is blue because of the way the sun's energy is being directed. … (wrong, and the sentence loops) |
| Classify each as a fruit or a vegetable: apple, carrot, banana, broccoli. | The fruit or vegetable is a fruit or vegetable. (repeated) | Peel the carrot, banana, broccoli. |
| Write a short poem about the ocean. | It repeats the request. | The ocean is a beautiful place. It is a place where you can swim, … (prose, repeats) |

**Test answers** (request | reference | SFT model):

| | Request | Reference | SFT model |
|---|---|---|---|
| right | Which is a bird or fish: Yellow-legged gull, Yellowfin tuna | Yellowfin tuna is a fish, Yellow-legged gull is a bird | Yellow-legged gull is a bird, Yellowfin tuna is a fish |
| right | Identify which instrument is string or percussion: Kisanji, Tonkori | Tonkori is string, Kisanji is percussion. | Tonkori is string, Kisanji is percussion |
| right form, wrong fact | What is the largest state by land size in the United States of America? | … is Alaska. | … is California |
| right form, wrong fact | Who wrote The History of Mr Polly | H. G. Wells | William Shakespeare |
| right form, wrong fact | Which characters belong to DC or Marvel Universe? Harvey Dent, Wilson Fisk | Harvey Dent is DC, Wilson Fisk is Marvel | Harvey Dent is Marvel, Wilson Fisk is DC |
| answer in the context | Was Michael Flavin wealthy at the time …? (with a passage) | No, he was deep in debt at the time. | No, Michael Flavin was not wealthy at the time he wrote it. |

Observations:

1. **SFT teaches the form.** The model writes the kind of answer the instruction asks for and stops with `<|end|>`. It labels every item of a classification and answers a context question from the passage. Role tokens, which leaked into answers on the synthetic tasks (6.22), appear in only 4 of the 500 test answers (`The best drum kit is the<|assistant|>…`).
2. **It does not teach facts.** Most wrong test answers have the right shape and a wrong name, date or number (California for Alaska, Shakespeare for H. G. Wells). The model knows what kind of answer is expected but not the fact. That knowledge has to come from pre-training, and 124 M parameters hold little of it.
3. **One epoch is enough.** Validation loss stops falling after one pass over the data (step 1,250) while training loss keeps falling, from 2.09 to 1.94. The second epoch only memorizes. More data, not more steps, would help.
4. **Greedy decoding still loops.** Longer answers repeat a sentence ("It is a place where you can feel the waves."), as in 6.18. Top-p sampling (6.19) or a repetition penalty would be the next things to try for answers longer than one sentence.

The same records in Korean are in 6.24.

Reproduce: `python tools/dolly_to_chat.py databricks-dolly-15k.jsonl dolly`, then the run above (CUDA build, 86 minutes), then `lm_chat --ckpt gpt.ckpt --ask "..."` or `lm_chat --ckpt gpt.ckpt --eval dolly_test.jsonl --max-tokens 100 --show 500`. For the test loss, run `gpt_train --init-from gpt.ckpt` with `--chat-val dolly_test.jsonl`, `--steps 0`, `--batch 4` and `--eval-batches 125`.


## 6.24 The same SFT in Korean: what GPT-2's English pre-training costs

After the same 2,000 steps on the same 10,000 instructions, translated into Korean, GPT-2 small does not answer in Korean. Its greedy answers loop on one phrase or break inside a character, for example `호주의 수도는 일반적으로 호주의 수도로 호주의 수도로 …`. The English model of 6.23 answers the same request with "The capital of Australia is Canberra." The model needs about 1.8 times as many nats per answer, with 4.4 times as many tokens, and training took 7.7 times as long. GPT-2 saw little Korean in pre-training, and its byte-level tokens spend about two tokens on every Hangul syllable.

**Data.** nlpai-lab/databricks-dolly-15k-ko[^dollyko] is databricks-dolly-15k translated by the DeepL API. It has the same 15,011 records in the same order: 14,949 categories agree, and the instructions match. `tools/dolly_to_chat.py --ids-from dolly --max-chars 1000000` keeps the records of the English split: 9,999 training, 500 validation and 500 test conversations. The data is CC BY-SA 3.0, is gated on Hugging Face and is not in this repository.

| Same 10,999 conversations | English (6.23) | Korean |
|---|---|---|
| Characters per conversation | 353 | 180 |
| Characters per GPT-2 token | 4.31 | 0.49 |
| Tokens per conversation (about) | 82 | 365 |
| Answer tokens trained per epoch | 0.52 M | 2.25 M (with a 769-token window) |
| Conversations cut at 257 / 513 / 769 tokens | 8 / – / – | 5,867 / 2,770 / 835 |

The translation has half the characters, but each Hangul syllable is three UTF-8 bytes, and GPT-2 learned few merges for them.

**Run.** Same settings as 6.23 except the window, which is 768 tokens. That is `--block 768 --batch 4 --grad-accum 2`, again 8 conversations per step, with `--lr 1e-4 --warmup 100 --steps 2000`. The run went at 330 tokens/s against 855 for English, because attention grows as T² per sequence and still runs on the CPU (6.21). A step holds three times as many positions, so a step took 19.7 s against 2.6 s, and the run took 10.9 hours against 86 minutes.

| Step | 250 | 500 | 1,000 | 1,250 | 1,500 | 2,000 |
|---|---|---|---|---|---|---|
| Validation loss, English (nats per token) | 2.648 | 2.579 | 2.546 | **2.538** | 2.548 | 2.550 |
| Validation loss, Korean (nats per token) | 1.345 | 1.243 | 1.129 | 1.099 | 1.074 | **1.053** |
| Validation loss, Korean, × 4.36 answer tokens per English one | 5.9 | 5.4 | 4.9 | 4.8 | 4.7 | 4.6 |

On the 500 test conversations, the Korean checkpoint scores **1.097 nats per answer token** and the English one 2.654. Per token, Korean looks easier. That is only because its tokens are small: one Hangul syllable is split into pieces, and the later pieces are easy to predict. Per answer, the comparison turns around:

| Test answers | English | Korean |
|---|---|---|
| Loss per answer token | 2.654 nats | 1.097 nats |
| Answer tokens per conversation | 51.6 | 225 (or more; some are cut) |
| **Loss per answer** | **≈ 137 nats** | **≈ 247 nats** |

The Korean model is about 1.8 times as uncertain about the same answer. Its validation loss was still falling at step 2,000, unlike the English one, so more steps would lower it. They would not close the gap: the English model reached its loss in one epoch.

**Answers** (greedy, `lm_chat --ask`, the requests of 6.23 in Korean):

| Request | Korean model |
|---|---|
| 프랑스의 수도는 어디인가요? | 프랑스의 수도는 일반적으로 프랑스에서 일반적으로 프랑스를 이용하여 일반적으로 프랑스를 � (ends in a broken character) |
| 공부할 때 집중력을 유지하는 팁 세 가지를 알려 주세요. | 아르프리카, 아르프리카, 아르프리카, … |
| 하늘은 왜 파란가요? | 하늘은 왜 파란가요? (repeats the request) |
| 다음을 과일과 채소로 분류하세요: 사과, 당근, 바나나, 브로콜리. | 사과는 분류하세요: 채소로 분류하세요. 브로콜리는 채소로 분류하세요. … |

*Corrected (chapter 6.25):* the first version of this table had answers to garbled requests. Windows passed the Korean `--ask` text in the system code page (CP949), not UTF-8, so GPT-2's byte tokenizer saw other bytes. The apps now declare UTF-8 as their code page. The answers above are from the same checkpoint with the request passed correctly; the two test rows and the losses were not affected.
| 호주의 수도는 어디인가요? (test) | 호주의 수도는 일반적으로 호주의 수도로 호주의 수도로 … |
| Context about the city of Korla (test) | 쿠를라는 쿠얼레라고도 하며, 신장에서 두 번째로 큰 도시입니다. (close to the reference) |

Observations:

1. **SFT cannot supply a language.** In English, SFT only had to teach the form, because GPT-2 already knew the language (6.23). In Korean it would have to teach the language from 2 M answer tokens. Most answers loop on one phrase such as `일반적으로` ("generally"), or repeat the request.
2. **Copying works, writing does not.** The model gets questions with a context passage right when it can copy a sentence from the passage (the Korla example). The attention patterns that copy are not tied to a language; producing new Korean text is.
3. **Byte tokens can break a character.** A Hangul syllable is three tokens of one byte each, or two after a merge. A greedy answer that picks a wrong second byte is no longer valid UTF-8 and shows broken characters. Character models (one syllable, one token, 3.3) cannot produce this.
4. **Per-token losses do not compare across languages or tokenizers.** Per token, Korean looks 2.4 times better; per answer, it is 1.8 times worse. Bits per character (3.1) or loss per answer is the measure.

For the assistant plan, a Korean assistant needs a model pre-trained on Korean text, with a tokenizer that has Korean merges. Two options are a Korean GPT-2 of the same size with its own tokenizer, or pre-training here on a Korean corpus (M5). SFT on an English model does not reach that point. The owner chose KoGPT2 (chapter 6.25).

Reproduce: `python tools/dolly_to_chat.py databricks-dolly-15k-ko.jsonl ko --max-chars 1000000 --ids-from dolly` after the English split of 6.23. Then run the command above (CUDA build, 10.9 hours), and finally `lm_chat --ckpt ko.ckpt --ask "..."`. The test loss is measured as in 6.23, with `--block 768`.

## 6.25 The same Korean SFT on KoGPT2

KoGPT2 (`skt/kogpt2-base-v2`)[^kogpt2] is GPT-2 small, with the same 12 layers, 768 channels and 125 M parameters, pre-trained by SK Telecom on Korean text with a Korean vocabulary of 51,200 tokens. After its import (sections 3.3 and 5.4) and the same 2,000 SFT steps on the same Korean Dolly conversations as 6.24, it answers `프랑스의 수도는 어디인가요?` with `프랑스의 수도는 파리입니다.`. It needs a third less loss per answer than GPT-2 needed (164 against 247 nats), and the run took 77 minutes instead of 10.9 hours. Its facts are still often wrong, and longer answers repeat a sentence: the same limits as the English model of 6.23. Chapter 6.26 removes the repetition at decoding time.

**Import check.** The tokenizer gives the ids of Hugging Face tokenizers on all 826,233 tokens of the Korean Dolly texts, on `data/sample.txt` and on text with emoticons (section 3.3). On the 500 test conversations joined as plain text, `lm_eval` gives 4.1106 nats per token (perplexity 60.98), the value of transformers to four digits (`tools/kogpt2_reference.py`). A token covers 2.38 characters of this text. The 0.49 of GPT-2 (6.24) means KoGPT2 needs about a fifth of the tokens.

**Chat tokens.** KoGPT2's vocabulary already has `<usr>`, `<sys>` and `</s>` (ids 2, 4, 1). `gpt_train --init-from kogpt2.ckpt --chat` uses them as user, assistant and end tokens instead of adding three rows to the embedding (section 3.9), so every row starts pre-trained.

**Run.** Settings of 6.23: `--block 256 --batch 8 --lr 1e-4 --warmup 100 --steps 2000 --eval-every 250 --eval-batches 16`. At 256 tokens only 16 of 9,999 training conversations are cut and no validation or test conversation is. Training ran at 948 tokens/s and took 77 minutes (6.24: 330 tokens/s with 768-token windows, 10.9 hours).

| Step | 0 | 250 | 500 | 1,000 | 1,500 | 2,000 |
|---|---|---|---|---|---|---|
| Training loss (nats per answer token) | 4.04 | 3.52 | 3.34 | 2.85 | 2.41 | 2.14 |
| Validation loss | 3.898 | 3.607 | 3.581 | 3.497 | 3.433 | **3.393** |

The validation loss still falls at step 2,000, but the training loss falls faster: the gap is the start of overfitting in the second epoch (2,000 steps are 1.6 epochs).

**Test loss** (500 test conversations, loss on the answer tokens; `gpt_train --steps 0`):

| Same Korean test answers | GPT-2 + SFT (6.24) | KoGPT2, no SFT | KoGPT2 + SFT |
|---|---|---|---|
| Loss per answer token | 1.097 nats | 4.143 nats | 3.628 nats |
| Answer tokens per conversation | 225 | 45.3 | 45.3 |
| **Loss per answer** | **≈ 247 nats** | ≈ 188 nats | **≈ 164 nats** |
| Loss per answer character (108.8 per answer) | 2.27 nats | 1.72 nats | 1.51 nats |

KoGPT2 is better before any SFT than GPT-2 after it. Per token its numbers look three times worse, because its tokens are words and parts of words, not bytes (6.24, observation 4). For reference, the English model of 6.23 needs about 137 nats per answer for the same records in English.

**Answers** (greedy, `lm_chat --ask`; the GPT-2 answers are those of the corrected 6.24 table):

| Request | GPT-2 + SFT (6.24) | KoGPT2 + SFT |
|---|---|---|
| 프랑스의 수도는 어디인가요? | 프랑스의 수도는 일반적으로 프랑스에서 … | 프랑스의 수도는 파리입니다. |
| 공부할 때 집중력을 유지하는 팁 세 가지를 알려 주세요. | 아르프리카, 아르프리카, … | 집중력을 유지하는 가장 좋은 방법은 공부하는 것입니다. (three times) |
| 신경망이 무엇인지 두 문장으로 설명해 주세요. | 신경망은 신경망이 무엇인지 두 문장으로 설명해 주세요. | 신경망에는 두 개의 단어가 있습니다. - 신경망 - 신경망 … |
| 다음을 과일과 채소로 분류하세요: 사과, 당근, 바나나, 브로콜리. | 사과는 분류하세요: 채소로 분류하세요. … | 바나나와 당근은 과일입니다. 브로콜리는 과일입니다. |
| 하늘은 왜 파란가요? | 하늘은 왜 파란가요? | 파란 하늘은 파란색, 노란색 또는 주황색입니다. |
| 호주의 수도는 어디인가요? (test) | 호주의 수도는 일반적으로 호주의 수도로 … | 호주의 수도는 시드니, 멜버른, 브리즈번, 콴즈, 콴즈, … |
| Context about the city of Korla (test) | 쿠를라는 쿠얼레라고도 하며, 신장에서 두 번째로 큰 도시입니다. | Korla는 중국어로 쿠를라, 만다린 중국어로 쿠얼레 또는 타림 유전의 생산 곳이기도 합니다. |

On 40 test conversations (`lm_chat --eval --show 40`), every answer is fluent Korean in the style of the references, for example `TV를 시청하는 이유는 여러 가지가 있습니다. 첫째, …`. Short factual answers are often wrong ("Tesla bought the Fremont factory in 1979"; the reference says May 2010), and long answers tend to repeat their last sentence.

Observations:

1. **Pre-training decides the language; SFT decides the form.** The architecture, size, data and settings are those of 6.24, and only the pre-training and the vocabulary changed. The model now writes correct Korean sentences and stops with `</s>`.
2. **Facts need a larger model.** Like English GPT-2 in 6.23, a 125 M model answers in the right form but often with wrong facts (Australia's capital, Tesla, the classification). Knowledge grows with parameters and pre-training data[^kaplan]; SFT on 10,000 examples does not add it.
3. **Repetition is a decoding problem as well.** Greedy decoding repeats the most likely sentence. Sampling with `--temperature` and `--top-p` (3.7) or a repetition penalty would reduce it; preference training (DPO, M7) is the step after SFT that teaches the model to avoid it.
4. **A word vocabulary is faster.** With 2.4 characters per token, a conversation fits a 256-token window, and training is 2.9 times as fast per token (948 against 330 tokens/s) and needs a fifth of the tokens.

**Licence.** KoGPT2 is CC BY-NC-SA 4.0. It may be used only non-commercially, and a model fine-tuned from it is under the same licence. The weights and the fine-tuned checkpoint are not part of this repository (chapter 9.3).

Setup: Windows 11, MSVC 19.44, CUDA build on the NVIDIA RTX 2000 Ada of 6.21, CPU with 20 threads.

Reproduce: download `config.json`, `tokenizer.json` and `pytorch_model.bin` of skt/kogpt2-base-v2 into `external/kogpt2`, then `python tools/kogpt2_to_safetensors.py external/kogpt2` and `gpt2_import --dir external/kogpt2 --out kogpt2.ckpt`. Train with `gpt_train --init-from kogpt2.ckpt --chat ko_train.jsonl --chat-val ko_val.jsonl` and the settings above (77 minutes), then run `lm_chat --ckpt gpt.ckpt --ask "..."`. Measure the test loss as in 6.23.

---

## 6.26 Repetition controls on the Korean assistant

The KoGPT2 assistant of 6.25 often answers greedily with a loop: a list item, a sentence or `<unk>` repeated until the answer limit. The repetition controls of section 3.7 change only decoding, not the weights. This section measures them on the same checkpoint and the same 500 Korean test conversations.

**Setup.** `lm_chat --ckpt ko_sft.ckpt --eval ko_test.jsonl --max-tokens 128 --answers-out F` with greedy decoding and one setting per row. *Unfinished* counts answers that reached 128 tokens without the end token. *Repeated 4-gram* counts answers in which a 4-gram of tokens occurs twice. Both are printed by `lm_chat`. The other columns come from `tools/answer_quality.py`:

- *chrF*[^popovic] is the character n-gram F-score against the reference answer (n = 1–6, β = 2, spaces removed, 0–100).
- *Repeated phrase* is the share of answers in which some 10-character string occurs twice. This count does not depend on the tokenizer, so it also applies to the references.
- *Distinct-4* is the number of distinct character 4-grams divided by all of them, pooled over the answers.

| Setting | Unfinished | Repeated 4-gram (tokens) | Tokens / answer | chrF | Repeated phrase | Distinct-4 | Characters | Time |
|---|---|---|---|---|---|---|---|---|
| greedy, no controls | 70 | 250 | 43.1 | 14.16 | 48.4 % | 0.298 | 96.2 | 132 s |
| `--repetition-penalty 1.2` | 4 | 52 | 24.9 | 15.06 | 9.2 % | 0.631 | 56.6 | 99 s |
| `--repetition-penalty 1.5` | 0 | 0 | 23.1 | 14.67 | 0.2 % | 0.685 | 53.8 | 81 s |
| `--no-repeat-ngram 3` | 3 | 0 | 29.7 | **15.38** | 10.6 % | 0.615 | 67.4 | 107 s |
| `--no-repeat-ngram 4` | 5 | 0 | 31.7 | 15.32 | 25.2 % | 0.558 | 72.2 | 109 s |
| `--repetition-penalty 1.2 --no-repeat-ngram 4` | 0 | 0 | 24.3 | 15.20 | 5.0 % | 0.663 | 55.5 | 85 s |
| `--repetition-penalty 1.2 --penalize-prompt` | 7 | 65 | 25.4 | 11.65 | 11.2 % | 0.605 | 57.1 | 112 s |
| references | — | — | 45.3 | — | 13.4 % | 0.703 | 108.8 | — |

**Results.**

- Without controls, 70 of the 500 answers (14 %) never end. Almost half contain a repeated 10-character phrase, against 13 % of the human references.
- Every control removes most of the loops. chrF rises from 14.2 to 15.0–15.4, because a loop adds characters that do not match the reference. The rise is small: the controls remove the repetition, not the factual errors.
- The n-gram ban needs no extra parameter, keeps answers longest (67–72 characters) and scores the highest chrF. Its bans work on tokens, so the same phrase can come back in other tokens: 10.6 % (n = 3) and 25.2 % (n = 4) of the answers still repeat a phrase.
- The repetition penalty cuts repeated phrases further (9.2 % at 1.2, 0.2 % at 1.5), but answers get shorter. The end token is exempt while every used token loses probability, so ending becomes relatively likely. The penalty also lowers frequent function tokens such as particles and `다.`, which the references use a lot. That costs chrF at θ = 1.5.
- Counting the request's tokens too (`--penalize-prompt`, the default of Hugging Face transformers) is clearly worse: chrF 11.65. A good answer reuses the words of the question, as in `야구는 …` for `야구란 무엇인가요?`. With the penalty on those words, the model rephrases or drifts.
- Fewer generated tokens also make the evaluation faster (81–112 s instead of 132 s).

**Answers** (first 120 characters; facts as the model gives them):

| Request | Greedy | `--no-repeat-ngram 3` | `--repetition-penalty 1.2` |
|---|---|---|---|
| 호주의 수도는 어디인가요? (reference: 캔버라) | 시드니, 멜버른, 브리즈번, 콴즈, 콴즈, 콴즈, … (to the limit) | 시드니, 멜버른, 브리즈번, 콴즈, 콴즈의 수도입니다. | 시드니, 멜버른, 브리즈번, 콴즈, 퍼스, 브리티시컬럼비아 주로 구성되어 있습니다. |
| 야구란 무엇인가요? | 야구 경기는 매년 4월 한 달 동안 진행됩니다. … 각 팀은 한 경기씩 총 10경기를 치릅니다. (repeated) | … 이 경기는 90개 팀으로 구성된 두 팀으로 구성됩니다. | … 이 기간 동안 경기장 주변에서 다양한 이벤트가 열립니다. |
| 동사란 무엇인가요? | 동사는 형용사를 설명하는 단어입니다. 동사에는 다음이 포함됩니다: `<unk><unk>…` | … `<unk><unk><unk>,<unk><unk>.` | … "S"와 같이 동사 또는 형용사가 있습니다. |

The loops are gone, but the answers stay wrong: Canberra never appears, and "a verb describes an adjective" is unchanged. Decoding can only choose among continuations the model already rates highly. Facts must come from training: more and better SFT data from the target domain, or a larger model.

**Choice.** For the Korean assistant, `--repetition-penalty 1.2 --no-repeat-ngram 4` is the default to try. It leaves no unfinished answers and no repeated token 4-gram, has the fewest repeated phrases after θ = 1.5, and keeps chrF within 0.2 of the best. `--no-repeat-ngram 3` alone is the choice when longer answers matter more. Neither changes the training or the test loss of 6.25. The controls are off by default, so earlier results are reproduced unchanged.

Setup: Windows 11, MSVC 19.44, CUDA build on the NVIDIA RTX 2000 Ada of 6.21, CPU with 20 threads; checkpoint of 6.25 (best validation loss, step 2,000).

Reproduce: for each setting, `lm_chat --ckpt ko_sft.ckpt --eval ko_test.jsonl --max-tokens 128 --show 0 --answers-out S.jsonl` plus the setting's options, then `python tools/answer_quality.py base.jsonl S1.jsonl …`.

---

## 6.27 Preference tuning with DPO: two experiments

DPO (section 4.20) trains on pairs of a better and a worse answer. Here the worse answer is the model's own greedy answer and the better one is the reference (`lm_chat --pairs-out`). Two experiments test the exit of M6 phase 2: does DPO after SFT lower a chosen kind of error compared with SFT alone? Every run starts from the same SFT checkpoint. The checkpoint with the lowest validation DPO loss is scored on the held-out test set.

### Synthetic tasks: exact answers

**Setup.** `chat_tasks --out tasks --train 20000 --val 600 --test 1200` (seed 1), the model of 6.15 (814,848 parameters), SFT for only 2,000 steps (batch 64, lr 10⁻³), so that half the answers are still wrong: 48.7 % exact match on the test requests. On the 20,000 training requests it gives 9,038 wrong answers, which become the training pairs; the validation requests give 305 validation pairs. Every run then trains 500 steps of 64 rows from the SFT checkpoint (32 pairs per DPO step), lr warmup 20 steps and cosine decay. CUDA build, about 25 s per run.

| Run | β | lr | `--sft-weight` | Val pair accuracy | Δ log p chosen / rejected | Test exact match |
|---|---|---|---|---|---|---|
| SFT checkpoint | | | | | | 0.487 |
| SFT continued on all training data | | 10⁻⁴ | | | | **0.535** |
| DPO | 0.1 | 10⁻⁴ | 0 | 0.859 | −15.2 / −23.4 | 0.059 |
| DPO | 0.1 | 10⁻⁵ | 0 | 0.790 | −5.7 / −8.8 | 0.233 |
| DPO | 0.5 | 10⁻⁵ | 0 | 0.816 | −2.8 / −5.1 | 0.333 |
| DPO | 1 | 10⁻⁵ | 0 | 0.846 | −1.1 / −2.8 | 0.412 |
| DPO + SFT | 0.1 | 10⁻⁴ | 1 | 0.836 | +0.3 / −1.7 | 0.418 |
| DPO + SFT | 0.5 | 10⁻⁴ | 1 | 0.862 | +0.1 / −2.2 | 0.401 |
| DPO + SFT | 0.5 | 3 × 10⁻⁵ | 1 | 0.836 | +0.1 / −1.6 | 0.453 |

- **DPO learns its objective.** From the first evaluation on, the model orders 79–88 % of the unseen validation pairs correctly.
- **The score falls anyway.** Every DPO run ends below the SFT checkpoint, and further below SFT continued for the same number of steps.
- **Without the SFT term, both answers lose probability.** The rejected answer just loses more. The more freedom β and the learning rate give, the larger the fall (−15 nats per chosen answer at β = 0.1, lr 10⁻⁴), and the worse the score: 5.9 % exact match.
- **Small edit distance.** Here a chosen and a rejected answer differ in one or two characters (`155` against `154`, `DALFGHUX` against `DALGHUHX`). Pal et al. describe exactly this case.[^dpop] The rows before the first difference cancel (4.20), so the whole gradient falls on a few positions. Lowering the wrong character there does not raise the right one; it spreads the probability over the other characters.
- **With `--sft-weight 1`** the chosen answers keep their probability (+0.1 nats), and the best run reaches 45.3 %. That is still below SFT alone.
- **Training on the chosen answers alone** (SFT on the 9,038 mistakes) raises the validation loss from the first evaluation. Its best checkpoint is the starting one, so it is not in the table.

### Korean assistant: loops

**Setup.** The KoGPT2 SFT model of 6.25. It answered 3,000 short training conversations (at most 550 characters, so prompt and answer fit 256 tokens) and the 500 validation conversations greedily, with up to 128 tokens. A pair was kept when the model's answer repeats a 10-character phrase and the reference does not: 1,146 training pairs and 193 validation pairs. DPO used β = 0.5, lr 10⁻⁵, 4 pairs (8 rows of 256 tokens) per step and 300 steps. It took 32 minutes, plus 6 minutes for the reference log-probabilities. Scoring used the 500 test requests of 6.26, greedy, 128 tokens.

| Model | Decoding | Unfinished | Repeated 4-gram (tokens) | chrF | Repeated phrase | Characters |
|---|---|---|---|---|---|---|
| SFT (6.25) | greedy | 70 | 250 | 14.16 | 48.4 % | 96.2 |
| DPO, best at step 300 | greedy | 66 | 328 | 10.98 | 66.0 % | 157.5 |
| DPO + SFT (`--sft-weight 1`), best at step 100 | greedy | 54 | 284 | 13.20 | 51.6 % | 95.7 |
| SFT (6.25) | `--repetition-penalty 1.2 --no-repeat-ngram 4` | 0 | 0 | **15.20** | 5.0 % | 55.5 |
| DPO | same | 2 | 0 | 11.73 | 3.8 % | 114.9 |
| DPO + SFT | same | 0 | 0 | 14.29 | 4.6 % | 68.4 |

- **On the training objective, DPO is a success.** Validation pair accuracy is 0.98, and the rejected answers lose 116 nats each.
- **On the test requests it is not.** DPO + SFT cuts the unfinished answers from 70 to 54. Repeated phrases stay as frequent as before (51.6 %), and pure DPO repeats even more (66 %) with longer answers.
- **The loops move instead of disappearing.** Pairs push down the specific loops the model produced on the training requests. On new requests it finds other ones, for example `홈 베이스에서 홈 베이스까지 이어지는 …` or `있다,있다,있다,…` where the SFT model had `콴즈, 콴즈, …`.
- **The answers change in other ways too.** Both DPO models now answer `호주의 수도는 어디인가요?` with `캔버라는 …`, but the next sentence is wrong again (`호주 북동부에 위치한`). On the test set, chrF falls.
- **The decoding controls of 6.26 do more.** They remove the loops on every request, cost nothing to train, and keep chrF highest. DPO on top of them lowers chrF.

**What this means.**

- The engine has a working DPO: the loss and the gradient are checked against finite differences, and the objective is learned in both experiments. Its effect depends on the pairs.
- Pairs made from the model's own mistakes against a reference are not what DPO is meant for. Those preferences exist only on the few tokens where the answers differ (synthetic tasks), or only on the specific loops the model produced (Korean).
- DPO is meant for two answers that are both plausible, where one is preferred: more helpful, more polite, better formatted. That needs pairs judged by people or by a stronger model, and those come with the owner's choice of target domain (M6 step 3).
- For loops, the decoding controls stay the method of choice. For wrong facts, SFT data from the domain is still the next step.

Setup: Windows 11, MSVC 19.44, CUDA build on the NVIDIA RTX 2000 Ada of 6.21, CPU with 20 threads.

Reproduce:

- *Synthetic tasks:*
  1. `chat_tasks --out tasks --train 20000 --val 600 --test 1200`
  2. `gpt_train --chat tasks_train.jsonl --chat-val tasks_val.jsonl --block 32 --layers 4 --heads 4 --embd 128 --batch 64 --steps 2000 --lr 0.001 --warmup 100 --save sft.ckpt`
  3. `lm_chat --ckpt sft.ckpt --eval tasks_train.jsonl --max-tokens 32 --pairs-out pairs_train.jsonl`, and the same for `tasks_val.jsonl`
  4. `dpo_train --ckpt sft.ckpt --pairs pairs_train.jsonl --pairs-val pairs_val.jsonl --batch 32 --steps 500 --warmup 20` with the settings of the table
  5. `lm_chat --eval tasks_test.jsonl`
- *Korean:* `lm_chat --ckpt ko_sft.ckpt --eval FILE --max-tokens 128 --pairs-out P` on the training and validation conversations. Keep the pairs whose rejected answer repeats a 10-character phrase and whose chosen answer does not. Then run `dpo_train --block 256 --batch 4 --steps 300 --warmup 20 --beta 0.5 --lr 1e-5 [--sft-weight 1]`, and score as in 6.26.

---

## 6.28 CPU performance (M3): cache-blocked matrix multiplication, AVX2 and the last serial loops

M3 replaces the dot-product loops of the CPU linear layers with the cache-blocked matrix multiplication of chapter 2.8 (`src/gemm.cpp`), compiles for AVX2 + FMA on x86-64 (`NN_AVX2`, chapter 5.1), and splits the loops that were still serial over the threads: LayerNorm parameter gradients, the embedding backward pass, AdamW, SGD and the gradient norm (chapter 2.7). Every result is still independent of the number of threads (`test_core` checks the products with 1 thread against all of them, bit for bit), and a row gives the same bits alone as in a batch (the batched-prefill test of `test_lm`, unchanged).

**Setup.** Windows 11, Intel Xeon w3-2535 (10 cores, 20 threads, 3.5 GHz base), MSVC 19.44 Release with OpenMP, CPU builds. "Before" is the version of 6.14 (`5c8cbee`). Each `nn_bench --large` number is the median of three runs, alternating between the builds. The GCC columns come from GCC 15.2 in WSL 2 (Ubuntu 26.04) on the same machine, which sees 12 threads, so that comparison runs both compilers with `OMP_NUM_THREADS=12`.

**Speed, 20 threads (MSVC):**

| Item | Before | M3 without AVX2 (`-DNN_AVX2=OFF`) | M3 (default) |
|---|---|---|---|
| Linear 1024×512×512, forward / backward | 51 / 32 GFLOP/s | 58 / 59 | **311 / 397** |
| Linear 8192×768×768, forward / backward | 61 / 33 GFLOP/s | 66 / 65 | **386 / 417** |
| Linear 8192×768×3072, forward / backward | 62 / 38 GFLOP/s | 66 / 68 | **418 / 592** |
| GPT L4 C128 T64 B8 training | 4,444 tokens/s | 7,161 | **15,214** (3.4×) |
| GPT L4 C384 T128 B16 training | 850 tokens/s | 1,192 | **3,731** (4.4×) |
| Generation, recompute (63 tokens) | 309 tokens/s | 299 | **579** |
| Generation with the KV cache | 2,554 tokens/s | 3,570–4,080 ¹ | **5,840** (2.3×) |
| Batched generation, 8 prompts | 7,433 tokens/s | 7,381–7,776 ¹ | **12,239** |
| Batched prefill, 8 prompts | 20,638 tokens/s | 21,936–22,788 ¹ | **51,083** |
| `gpt_train` C128 T128, 300 steps (command of 6.13) | 132 s | – | **44 s** (3.0×) |
| `gpt_train` C384 T256 L6, 60 steps (command of 6.13) | 589 s | – | **135 s** (4.4×) |

¹ Two runs of `nn_bench` (without `--large`) of the final portable build.

The two `gpt_train` runs print the same training and validation losses as before (2.3657 and 2.5242). The weights differ in the last bits (the weight checksums printed at the end differ), because a fused multiply-add rounds once where a multiplication and an addition round twice.

The threads do not change the bits: a 30-step `gpt_train` on `data/sample.txt` (`--steps 30 --seed 1`) prints the same weight checksum with 1, 7 and 20 threads (MSVC) and with 1 and 12 threads (GCC). MSVC and GCC print different checksums, before M3 as after: their `exp` and their vectorization of the other loops round differently.

**Compilers, 12 threads:**

| Item | MSVC before | GCC before | MSVC M3 | GCC M3 |
|---|---|---|---|---|
| Linear 8192×768×3072, forward / backward | 59 / 34 GFLOP/s | 37 / 82 | 367 / 538 | 380 / 624 |
| GPT L4 C128 T64 B8 training | 5,243 tokens/s | 7,511 | 18,096 | **27,240** |
| GPT L4 C384 T128 B16 training | 801 tokens/s | 1,259 | 3,991 | **6,468** |
| Generation with the KV cache | 3,396 tokens/s | 2,157 | 5,873 | 6,369 |
| Batched generation, 8 prompts | 11,253 tokens/s | 7,721 | 13,496 | 15,199 |

**One thread** (`OMP_NUM_THREADS=1 nn_bench`, one run each):

| Item | MSVC before | GCC before | MSVC M3 | GCC M3 |
|---|---|---|---|---|
| Linear 1024×512×512, forward / backward | 8.7 / 4.6 GFLOP/s | 4.9 / 19.9 | 82.6 / 85.5 | 97.8 / 94.0 |
| GPT L4 C128 T64 B8 training | 872 tokens/s | 1,833 | 5,681 | 8,813 |
| Next-token latency (recompute) | 17.1 ms | 22.8 ms | 4.2 ms | 3.1 ms |

### Observations

1. **The products got 6–16× faster.** One thread now reaches 83–98 GFLOP/s. One core with two FMA units does 32 single-precision operations per cycle, 112 GFLOP/s at the 3.5 GHz base clock, so the micro-kernel runs close to the hardware. On 20 threads the products reach 390–590 GFLOP/s; the 20 threads run on 10 cores, and two threads of a core share its FMA units. With the AVX2 kernel 12 threads train faster than 20 (3,991 against 3,731 tokens/s for C384), because the second thread of a core adds little to a kernel that already keeps the FMA units busy.
2. **Most of the gain needs AVX2.** Without it, the same packed loops reach only 58–68 GFLOP/s with MSVC: the portable 4 × 8 kernel runs on SSE2 without fused multiply-adds. Blocking alone still doubles the backward pass (38 → 68 GFLOP/s) and trains 1.4× faster, because the old backward loops streamed the whole of x or W once per output row.
3. **Training gains less than the products (3.0–4.4×).** A C384 step does about 90 GFLOP of products (6 × parameters × tokens). At 40–60 GFLOP/s that was about 2.1 of the 2.4 seconds of a step. At 400–600 GFLOP/s it is about 0.2 of 0.5 seconds, so attention, softmax, LayerNorm and GELU now take most of the step. This is Amdahl's law, as on the GPU (6.14).
4. **Generation gains 2.3×.** Decoding multiplies one row per sequence. Before, one row was one task on one thread. Now the few-row path splits the outputs over all threads and still reads the weights in place.
5. **GCC trains 1.5–1.6× faster than MSVC, with the same products.** The products use the same intrinsics with both compilers and run at about the same speed. The rest of the step (attention, softmax and LayerNorm loops) is plain C++, and GCC vectorizes it better. The single-thread gap of chapter 6.5 has moved from the products to those loops, which are the next CPU target (done in 6.29).
6. **No BLAS backend.** On one thread the kernel is within about 15 % of the core's peak at base clock, so a BLAS library would add a dependency for little gain on these sizes. The CMake option stays a possible later addition (ROADMAP M3).

Reproduce (in the repository root; `cuda-step3` is a worktree at `5c8cbee`):

```
cmake -S . -B build-cpu -G "Visual Studio 17 2022"
cmake -S . -B build-noavx -G "Visual Studio 17 2022" -DNN_AVX2=OFF
build-cpu/bin/nn_bench --large
OMP_NUM_THREADS=12 build-cpu/bin/nn_bench --large
build-cpu/bin/gpt_train --text data/tinyshakespeare.txt --block 128 --layers 4 --heads 4 --embd 128 --batch 16 --steps 300 --eval-every 100 --sample-tokens 0 --seed 1
# WSL 2, GCC 15.2:
cmake -S . -B ~/nnb-gcc -DCMAKE_BUILD_TYPE=Release && cmake --build ~/nnb-gcc -j 12 --target nn_bench
OMP_NUM_THREADS=12 ~/nnb-gcc/bin/nn_bench --large
```

## 6.29 CPU performance (M3, second part): attention as products, reused buffers, vector GELU

After 6.28 the products ran at 400–700 GFLOP/s, and the rest of a CPU training step took most of its time. The second part of M3 (chapter 2.8.1) computes attention with the blocked matrix multiplication, reuses the memory of large tensors instead of faulting it in again every step, and computes GELU's `tanh` eight values at a time with AVX2. Results still do not depend on the number of threads, and cached generation still gives the same bits as a full forward pass (`test_lm`).

**Setup.** As in 6.28: Windows 11, Xeon w3-2535 (10 cores, 20 threads), MSVC 19.44 Release, CPU builds; GCC 15.2 in WSL 2 with 12 threads. "M3 part 1" is master after PR #30 (`65e9512`), measured again alongside this version. Each `nn_bench --large` number is the median of three runs, alternating between the builds; one-thread numbers are one run each. The `gpt_train` times are the training times it prints (evaluations included).

**Where the time went.** `gpt_train` C384 L6 T256 B16, 10 steps and the final evaluation (16 forward batches), 20 threads, MSVC. Seconds summed over all calls, from temporary timers, one run each:

| Part | M3 part 1 | This version |
|---|---|---|
| Linear layers, forward + backward | 13.8 + 5.1 | 6.8 + 3.2 |
| Attention (without its linear layers) | 10.1 + 3.2 | 1.3 + 0.4 |
| GELU | 5.3 + 1.1 | 1.0 + 0.2 |
| LayerNorm | 2.9 + 0.8 | 0.4 + 0.3 |
| Training throughput | 2,026 tokens/s | 6,084 tokens/s |

**Speed, 20 threads (MSVC):**

| Item | M3 part 1 | This version |
|---|---|---|
| Linear 1024×512×512, forward / backward | 343 / 446 GFLOP/s | 616 / 600 |
| Linear 8192×768×768, forward / backward | 436 / 524 GFLOP/s | 695 / 643 |
| Linear 8192×768×3072, forward / backward | 456 / 680 GFLOP/s | 595 / 688 |
| GPT L4 C128 T64 B8 training | 18,393 tokens/s | **31,592** (1.7×) |
| GPT L4 C384 T128 B16 training | 4,250 tokens/s | **9,151** (2.2×) |
| Next-token latency (recompute, 64 tokens) | 2.7 ms | 1.6 ms |
| Generation with the KV cache | 5,592 tokens/s | 6,255 |
| Batched generation, 8 prompts | 13,065 tokens/s | 14,020 |
| Batched prefill, 8 prompts | 54,480 tokens/s | 60,523 |
| `gpt_train` C128 T128, 300 steps (command of 6.13) | 53 s | **18 s** (2.9×) |
| `gpt_train` C384 T256 L6, 60 steps (command of 6.13) | 131 s | **54 s** (2.4×) |

Both `gpt_train` runs print the same training and validation losses as before (2.3657 and 2.5242). The weights differ in the last bits: attention now adds its products with fused multiply-adds, and GELU's `tanh` rounds differently from the library's.

**Compilers, 12 threads:**

| Item | MSVC part 1 | GCC part 1 | MSVC now | GCC now |
|---|---|---|---|---|
| Linear 8192×768×3072, forward / backward | 402 / 568 GFLOP/s | 396 / 631 | 496 / 575 | 549 / 660 |
| GPT L4 C128 T64 B8 training | 19,341 tokens/s | 30,091 | 33,659 | **36,683** |
| GPT L4 C384 T128 B16 training | 4,594 tokens/s | 7,119 | 8,382 | **9,334** |
| Generation with the KV cache | 5,835 tokens/s | 6,347 | 6,055 | 5,890 |
| Batched generation, 8 prompts | 13,921 tokens/s | 15,651 | 16,266 | 16,323 |

**One thread:**

| Item | MSVC part 1 | GCC part 1 | MSVC now | GCC now |
|---|---|---|---|---|
| Linear 1024×512×512, forward / backward | 82.0 / 92.7 GFLOP/s | 99.6 / 101.0 | 96.1 / 99.5 | 100.1 / 100.9 |
| GPT L4 C128 T64 B8 training | 6,082 tokens/s | 9,082 | 11,032 | 12,105 |
| Next-token latency (recompute) | 4.2 ms | 3.0 ms | 2.4 ms | 2.1 ms |

### Observations

1. **Fresh memory was the largest cost.** Reusing freed blocks alone doubled the C384 training throughput. The linear layers show it best: their products did not change, yet their time halved (18.9 → 10.0 s in the profile), because each call allocated and zero-filled a new output and copied its input for the backward pass, and every page of a fresh block faults on first touch. The same effect raises the `nn_bench` linear numbers, which include allocating the output.
2. **Attention got 7× faster** (13.3 → 1.7 s in the profile). Scores and weighted sums are now products that keep their operands in cache, instead of a dot product per score.
3. **MSVC has caught up with GCC.** With 12 threads GCC trained 1.55× faster than MSVC after part 1 and 1.1× faster now. GCC gains less from this part (1.2–1.3×): its loops were already vectorized, and the Linux allocator probably keeps more freed memory mapped, so it paid less for fresh pages. The remaining gap is about the size of run-to-run variation.
4. **Generation barely changes.** Decoding was already limited by the products of its few rows: KV-cache generation is within −7 % (GCC) to +12 % (MSVC, 20 threads) of part 1. Recomputing generation and single-prompt latency gain the most (1.5–1.7×), because they run attention over the whole context.
5. **Small batches need care with threads.** With fewer (batch, head) pairs than threads, a first version let every small product wake all threads and made the next-token latency 13 ms instead of 2.7. The forward pass now uses (pair, block of 64 rows) as its tasks, and the backward pass keeps small pairs whole.
6. **Memory.** The pool keeps up to 4 GiB of freed blocks for reuse. A training run reuses them every step; a program that keeps changing tensor sizes can hold up to that much more memory than it uses.

The threads do not change the bits: the 30-step `gpt_train` of 6.28 prints the same weight checksum with 1, 7 and 20 threads (MSVC, `15bb8c468fc66179`) and with 1 and 12 threads (GCC, `cd6913c035564256`).

Reproduce: the commands of 6.28 (`nn_bench --large`, `OMP_NUM_THREADS=12 nn_bench --large`, `OMP_NUM_THREADS=1 nn_bench` and the two `gpt_train` runs of 6.13), with a build of master at `65e9512` for comparison.

## 6.30 Mixed precision (M3, third part): bf16 and fp16 products

The last item of M3 (chapter 2.8.2): with `--precision bf16` or `fp16` the linear layers multiply 16-bit inputs and weights with float sums, and keep their input for backward in 16 bits. Weights, gradients and AdamW stay float, and fp16 scales the loss.

**Setup.** Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release; NVIDIA RTX 2000 Ada Generation (16 GB, sm_89), CUDA 12.9. The CPU numbers come from the CPU build. The GPU numbers come from the CUDA build, where only products of at least $2^{22}$ multiply-adds and their activations run on the GPU, as in 6.13. Each `nn_bench --large` number is the median of three runs, alternating fp32, bf16 and fp16. `gpt_train` throughputs are one run each, and peak GPU memory is the most memory held by tensors at once (the caching allocator's count, now printed by `gpt_train`).

**Speed on the GPU:**

| Item | fp32 | bf16 | fp16 |
|---|---|---|---|
| Linear 8192×768×768, backward | 5,146 GFLOP/s | 18,011 | 17,250 |
| Linear 8192×768×3072, backward | 5,423 GFLOP/s | 19,918 | 20,007 |
| GPT L4 C128 T64 B8 training (`nn_bench`) | 111,659 tokens/s | 117,920 (1.06×) | 117,497 |
| GPT L4 C384 T128 B16 training (`nn_bench`) | 48,421 tokens/s | **67,041** (1.38×) | 66,960 |
| `gpt_train` C384 L6 T256 B16, 1000 steps | 25,463 tokens/s | **32,494** (1.28×) | 32,318 |
| `gpt_train` C768 L8 H12 T256 B16 (57 M parameters), 20 steps | 7,704 tokens/s | **11,951** (1.55×) | 12,074 |
| Peak GPU memory, C384 L6 T256 B16 | 977 MiB | 852 (−13 %) | 852 |
| Peak GPU memory, C768 L8 T256 B16 | 2,971 MiB | 2,639 (−11 %) | 2,639 |

The `nn_bench` forward numbers are not comparable: in fp32 each call uploads a fresh copy of the host input, while the 16-bit path converts the input's cached GPU copy. During training the activations stay on the GPU in both cases.

**Speed on the CPU (20 threads):**

| Item | fp32 | bf16 | fp16 |
|---|---|---|---|
| Linear 1024×512×512, forward / backward | 546 / 546 GFLOP/s | 502 / 459 | 560 / 520 |
| Linear 8192×768×3072, forward / backward | 577 / 657 GFLOP/s | 613 / 531 | 609 / 558 |
| GPT L4 C128 T64 B8 training | 25,137 tokens/s | 26,325 | 27,372 |
| GPT L4 C384 T128 B16 training | 7,935 tokens/s | 8,266 | 8,044 |
| Peak working set, `gpt_train` C768 L8 T256 B16 | 3,468 MB | 3,183 (−8 %) | — |
| Generation with the KV cache (one run) | 5,816 tokens/s | 2,309 | 2,268 |
| Batched generation, 8 prompts (one run) | 12,624 tokens/s | 9,228 | 8,944 |

**Loss.** tiny-shakespeare, character tokenizer, C384 L6 H6 T256 B16, 1000 steps on the GPU, two seeds. The first column is the best validation estimate that `gpt_train` prints. The others are the exact loss of `lm_eval --val-fraction 0.1` on the saved checkpoint, scored with fp32 products and, in the last column, with the products of training:

| Training precision | seed | best val (estimate) | exact, fp32 | exact, training precision |
|---|---|---|---|---|
| fp32 | 1 | 1.5963 | 1.6297 | — |
| bf16 | 1 | 1.6062 | 1.6397 | 1.6396 |
| fp16 | 1 | 1.6016 | 1.6372 | 1.6372 |
| fp32 | 2 | 1.5922 | 1.6283 | — |
| bf16 | 2 | 1.5888 | 1.6278 | 1.6278 |
| fp16 | 2 | 1.5894 | 1.6257 | 1.6257 |

No fp16 run overflowed (the loss scale stayed at 65536, no step skipped). The 300-step runs of `gpt_sample_text` end at 2.3000 (fp32), 2.3001 (bf16) and 2.3000 (fp16).

### Observations

1. **The tensor cores give the speed.** In bf16 and fp16 the GPU's large products run 3.5–3.7× faster than in fp32. A training step gains less, because attention, softmax, LayerNorm and the optimizer stay float: 1.06× for the small C128 model, 1.3–1.4× at C384 and 1.55× at C768, where the products take a larger share of the step. fp16 and bf16 run at the same speed.
2. **Memory falls by 11–13 %, not by half.** Only the inputs that the linear layers keep for backward are halved. The attention weights ($B \cdot H \cdot T^2$ floats per layer), the LayerNorm and GELU inputs and the float weights with their AdamW moments are unchanged. Halving them too would need 16-bit storage in those layers as well.
3. **The loss is the same within run-to-run variation.** Across precisions, the exact held-out losses differ by −0.003 to +0.010 nats, which is the size of the difference between two seeds of the same 16-bit run (0.012 for bf16). Scoring a trained model with 16-bit products instead of fp32 changes its loss by at most 0.0001. bf16 keeps only 8 significant bits per operand, but every sum is float, and the rounding errors of different terms are independent and largely cancel.
4. **On the CPU it saves memory, not time.** AVX2 has no 16-bit arithmetic, so the CPU converts while it packs the operands (chapter 2.8.2), and the micro-kernel is the same. Large forward products run at the same speed; backward products are 10–20 % slower because the 16-bit gradient is converted again for each panel. Whole training steps are within run-to-run variation of fp32 (±5 %). In single runs of `gpt_train` at C384 T256 they were 10 % slower.
5. **Decoding gets slower.** One generated token multiplies one row by every weight matrix, so the 16-bit path converts every weight twice per token (rounding, then unpacking): KV-cache generation runs at 40 % of the fp32 speed. `gpt_train` therefore decodes its final sample and the `--chat` score in fp32. A cache of the rounded weights would remove this, but it needs to know when the weights change.
6. **The checks.** On the CPU, a 16-bit linear layer gives bit for bit the float result on the rounded operands, for large products and for the few-rows path of decoding. The software rounding agrees with the F16C instructions on all $2^{16}$ fp16 values and a million float bit patterns, and ties go to even. The GPU's conversion kernels round to the same bits as the CPU. Its 16-bit products agree with the CPU's to a relative error of $6\cdot 10^{-7}$ (`test_cuda`). An interrupted and resumed fp16 run whose loss scale starts at $10^{12}$ (20 skipped steps) ends with the same weights as an uninterrupted one (`gpt_resume_fp16_bit_identical`).

Reproduce: `nn_bench --large --precision P` with the CPU and the CUDA build (`NN_CUDA=0` for the CPU column); `gpt_train --text data/tinyshakespeare.txt --block 256 --layers 6 --heads 6 --embd 384 --batch 16 --steps 1000 --eval-every 100 --precision P --seed S`; `lm_eval --ckpt CKPT --text data/tinyshakespeare.txt --val-fraction 0.1 --precision P`.

## 6.31 A 29 M base model trained from scratch on TinyStories (M6 step 4)

Step 4 of M6: instead of importing GPT-2, train a base model of our own from random weights. TinyStories[^tinystories] is a corpus of short stories in simple English, written by GPT-3.5 and GPT-4 for models of a few million parameters. Version 2 (stories by GPT-4 only) has 2.2 GB of training text and 22.5 MB of validation text. At this size the BPE trainer and the encoder have to work in segments on all threads (section 3.3).

**Setup.** Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release, CUDA 12.9 build on an NVIDIA RTX 2000 Ada Generation (16 GB).

- **Model:** 8 layers, 512 channels, 8 heads, context 256, RoPE, tied input and output embeddings, and a byte-level BPE vocabulary of 8,192 trained on the training file: **29,414,400 parameters**.
- **Training:** bf16 products (6.30), batch 32 (8,192 tokens per step), AdamW with lr $10^{-3}$, 1,000 warm-up steps, cosine decay to $10^{-4}$, 30,000 steps, seed 1.
- **Validation:** `--val-text` keeps the whole validation file as the held-out set. Every 1,000 steps the loss is estimated on 20 random batches of it and on 20 of the training text.

```
gpt_train --text TinyStoriesV2-GPT4-train.txt --val-text TinyStoriesV2-GPT4-valid.txt \
  --tokenizer bytebpe --vocab 8192 --block 256 --batch 32 --embd 512 --layers 8 --heads 8 \
  --rope --tie-weights --precision bf16 --steps 30000 --warmup 1000 --lr 0.001 \
  --eval-every 1000 --eval-batches 20 --save ts30m.ckpt --log ts30m.csv
```

**Preparing the data:**

| Item | Value |
|---|---|
| Training the tokenizer (8,192 tokens, 2.2 GB) | 6.9 s |
| Encoding the training and validation text | 13.9 s |
| Characters per token | 4.065 |
| Tokens, train / validation | 547,834,116 / 5,533,050 |
| Peak host memory | 4.6 GB |

Before this change the run could not start, for two reasons. Reading stopped at 2,147,483,647 bytes, because an MSVC string stream holds at most `INT_MAX` bytes. And splitting the whole text into characters at once would have needed about 53 GB.

**Choosing the batch** (short probes on the validation file, bf16):

| Batch × context | tokens/s | Peak GPU memory |
|---|---|---|
| 16 × 512 | 10,948 | 4,129 MiB |
| **32 × 256** (used) | 15,117 | 3,617 MiB |
| 64 × 256 | 15,302 | 6,786 MiB |

**Loss during training** (estimates on 20 batches each):

| Step | Tokens seen | lr | Train | Val |
|---|---|---|---|---|
| 0 | 0 | 0 | 9.1053 | 9.1059 |
| 1,000 | 8.2 M | 0.00100 | 2.2527 | 2.2632 |
| 2,000 | 16.4 M | 0.00100 | 1.9099 | 1.9159 |
| 5,000 | 41 M | 0.00096 | 1.6584 | 1.6630 |
| 10,000 | 82 M | 0.00080 | 1.5278 | 1.5305 |
| 15,000 | 123 M | 0.00057 | 1.4495 | 1.4573 |
| 20,000 | 164 M | 0.00034 | 1.3737 | 1.3862 |
| 25,000 | 205 M | 0.00016 | 1.3130 | 1.3252 |
| 30,000 | 246 M | 0.00010 | 1.2801 | **1.2943** |

**Exact held-out loss.** `lm_eval` scores every token of the validation file (5,533,049 tokens):

| Context window | Loss (nats/token) | Perplexity | Bits per character | Time |
|---|---|---|---|---|
| windows of 256, one after another | **1.2968** | 3.658 | 0.4602 | 451 s |
| windows of 256 moved by 128 (`--stride 128`) | 1.1912 | 3.291 | 0.4227 | 675 s |

**Cost:**

- 17,453 s (4.85 hours) of training at 14,846 tokens/s on average, plus 21 s to prepare the data.
- 246 M tokens, 8.4 tokens per parameter (the compute-optimal ratio is about 20[^chinchilla]).
- About $6 \cdot N \cdot D = 4.3 \cdot 10^{16}$ floating-point operations,[^kaplan] or 2.5 TFLOP/s sustained.
- Peak GPU memory 3,617 MiB.

**Samples** (`lm_generate`, temperature 0.8, top-p 0.95, seed 1, prompts in bold, cut at the first `<|endoftext|>`):

> **Lily wanted to fly.** She said, "I want to fly like the bird. Can I try?" The bird said, "I will help you. We will be fast." So, the bird started to fly with Lily.
> But, the bird did not see a big rock in the road. The bird hit the rock and fell down. The bird was sad. Lily saw the bird fall and came to help. She said, "I will get help." Lily got a ladder and climbed up. She was safe now. The bird said, "Thank you, Lily." Lily smiled and they became good friends.

> **The little dog was sad because** he lost his toy. Tom wanted to help the dog find it. They looked everywhere in the big house. At last, they found the toy under the couch. The dog was so happy to have his toy back. Tom felt good that he could help his friend.

The end-of-training sample of `gpt_train` (prompt "Once upon a time") tells a whole story: a boy throws his ball into a tree, cannot get it back, and a bird brings it down.

### Observations

1. **The model writes coherent simple stories.** Names stay consistent within a story, dialogue is punctuated correctly, and a story has a beginning, a problem and an end, followed by `<|endoftext|>` and a new story. The logic is not always right: in the first sample the bird hits a rock "in the road" while flying, and Lily climbs a ladder to be safe. The TinyStories paper describes the same picture for models of this size: fluent grammar comes first, and consistency of the plot improves with more parameters.
2. **The loss was still falling when training stopped.** In the last 5,000 steps the validation estimate fell by 0.031 nats, with the learning rate already near its minimum. With 8.4 tokens per parameter the run is below the compute-optimal ratio, so a longer run, or the same compute on a smaller model, would give a lower loss.
3. **The validation estimate is accurate.** The estimate on 20 random batches (1.2943) is 0.0025 nats below the exact loss over all 5.5 M tokens (1.2968). Both score windows of 256 in which a token sees, on average, 128 tokens before it.
4. **Longer context lowers the loss by 0.106 nats.** With windows moved by 128, every scored token sees at least 128 tokens before it, and the loss falls from 1.2968 to 1.1912 (perplexity 3.66 → 3.29). The first tokens of a story-sized window carry most of the loss: a model that sees the story so far predicts its names and plot. The stride-128 run took 675 s, part of it beside the CPU test suite.
5. **Train and validation stay close.** Batches start at random positions, so after 246 M tokens about 36 % of the training tokens have been seen at least once and 7.5 % twice or more ($1 - e^{-0.45}$ and $1 - e^{-0.45}(1 + 0.45)$). The gap between the training and validation estimates grows from 0.003 at step 10,000 to 0.014 at step 30,000. This is small, and it is not the overfitting of 6.4, where the model saw an 8k-character text about 245 times.
6. **The cost estimate of the plan holds.** The assistant plan assumed 2–3 TFLOP/s sustained and 5–8 hours for 300 M tokens. The measured rate of 2.5 TFLOP/s (counting $6N$ per token, without attention) gives 5.9 hours for 300 M tokens. bf16 is what makes this possible: in fp32 the same step runs about 1.3–1.5× slower (6.30).
7. **Data preparation is not the cost.** Training the tokenizer and encoding 2.2 GB took 21 s, against almost 5 hours of training. Every start, `--resume` included, repeats these 21 s.

Reproduce: the command above; `lm_eval --ckpt ts30m.ckpt --text TinyStoriesV2-GPT4-valid.txt --batch 32 [--stride 128]`; `lm_generate --ckpt ts30m.ckpt --prompts "Once upon a time|Lily wanted to fly|The little dog was sad because" --tokens 200 --temperature 0.8 --top-p 0.95`.

## 6.32 The KV cache on the GPU

Generation used to be the last part of the engine that ran on the CPU only (6.14): a decoding step works on one row per sequence, below the GPU threshold of every product. With `--kv-device gpu` the cache lives in GPU memory and the whole step runs there (section 4.10). `auto` chooses it from $2^{23}$ multiply-adds per token.

**Setup.** Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release; NVIDIA RTX 2000 Ada Generation (16 GB), CUDA 12.9. `lm_generate`, greedy (`--top-k 1`), fp32, best of two runs, CUDA initialized before the clock starts.

- **Columns:** "GPU" is the cache on the GPU. "Host, CUDA build" is the same binary with `--kv-device cpu`: products large enough for the GPU, such as the head, still go there. "CPU" is the same binary with `NN_CUDA=0`.
- **Single sequence:** prompt "Once upon a time", then 500 tokens.
- **Batch:** 8 prompts of 4–6 tokens, then 200 tokens each.
- **Models:**
  - GPT-2 small, imported (6.18).
  - The TinyStories model of 6.31.
  - Four models with untrained weights: two GPT-2-sized ones and two small ones. Their speed does not depend on the values.
  - "Work" is the weight products per token, $12 L C^2 + V C$ multiply-adds.

| Model | Work | GPU | Host, CUDA build | CPU | GPU / CPU | Batch 8: GPU | Batch 8: CPU |
|---|---|---|---|---|---|---|---|
| C256 L4, char (V 65) | 3.2 M | 1,396 | 1,899 | **2,734** | 0.51× | **8,436** | 6,826 |
| C384 L6, char (V 65) | 10.6 M | **933** | 528 | 805 | 1.16× | **5,508** | 2,126 |
| TinyStories C512 L8 (V 8,192), 6.31 | 29.4 M | **535** | 234 | 223 | 2.4× | **1,845** | 687 |
| C768 L8, char (V 65) | 56.7 M | **417** | 131 | 146 | 2.9× | **3,037** | 577 |
| GPT-2 shape C768 L12 (V 13,731) | 95.5 M | **237** | 92 | 88 | 2.7× | **998** | 301 |
| GPT-2 small (V 50,257) | 123.5 M | **163** | 80 | 69 | 2.4× | **402** | 183 |

(tokens per second; the batch columns count the tokens of all 8 sequences.)

**Exactness.**

- **Greedy text:** the GPU and CPU outputs are byte for byte the same in every run that was compared:
  - TinyStories: 300 and 1,000 tokens, the last 744 of them past the 256-token window.
  - GPT-2: 500 tokens, and 4 prompts × 150 tokens in a batch.
  - The GPT-2-shaped model: 500 tokens.
- **`test_cuda`:** compares every logit of batched and single generation with RoPE and with learned positions, past a full cache, and finds the largest difference at 0.001 of the allowed $2 \cdot 10^{-5}$ relative error. It also checks that the GPU runs are reproducible from one run to the next.

**What one token costs on the GPU** (Nsight Systems, TinyStories model, 200 tokens):

| Item | Per token |
|---|---|
| Kernel launches | 123 (8 layers × 15, plus embedding, LayerNorm, head) |
| CPU time per launch (Windows) | 9.9 µs on average |
| GPU busy | about 0.9 ms (cuBLAS matrix-vector products 0.6 ms, `kv_attend` 0.14 ms) |
| Copies | 4.5 (the step's row table up, the logits down) |

### Observations

1. **The GPU is faster from about 10 M multiply-adds per token.** For one sequence it is 2.4–2.9× faster than the CPU from the TinyStories model up, and still 1.16× at C384 L6. At C256 L4 the CPU is twice as fast, because a step is too small to hide 123 launches. With 8 sequences the GPU wins for every model, by 1.2× (C256) to 5.3× (C768 L8), because the same launches serve eight rows. `auto` therefore switches at $2^{23}$ multiply-adds per token.
2. **A step is bound by launches, not by the GPU.** The kernels of a TinyStories token take about 0.9 ms on the GPU, but the step takes 1.9 ms: each of the 123 launches costs about 10 µs of CPU time under Windows' display driver model. Fusing kernels (the bias into the product, `kv_append` into `kv_attend`) or recording a step as a CUDA graph would cut this. A graph needs buffers whose addresses do not change from step to step, which the caching allocator does not promise yet. (Chapter 6.33 did both. Fewer launches gained 1.04–1.45× for one sequence, less than this estimate: under Windows the queued launches only partly overlap the GPU's work. The larger hidden cost was the sampling on the host.)
3. **The GPU path needs weights that stay put.** A first version reached only 221 tokens/s on the TinyStories model. Two causes were found:
   - **The embedding table went up again for every token** (16.7 MB here, 154 MB for GPT-2). The embedding was read on the host, which marks the GPU copy of the table stale, and the tied head then uploaded it again. The rows are now gathered on the GPU.
   - **Every layer copied its input for backward, also when no backward follows** (42 small GPU copies per token). Inference mode (`set_training(false)`, which every loaded model is in) now keeps no input in `Linear`, `GELU` and the tied head; a backward after such a forward stops with an error.
4. **The same stale-table problem slowed the host cache in CUDA builds.** The embedding's CPU path read the table with a non-const access, so the GPU copy of a tied table became stale and the head uploaded it for every token. A const read fixes it: GPT-2 with `--kv-device cpu` in the CUDA build went from 30 to 66 tokens/s in the same single run, and now matches the CPU build.
5. **Memory.** One sequence's cache holds $L \cdot 2 \cdot T \cdot C$ floats at full `block_size`: 75.5 MB for GPT-2 (12 · 2 · 1,024 · 768 · 4 bytes), 8.4 MB for the TinyStories model. It is allocated once per sequence and reused by the next generation.

Reproduce: `lm_generate --ckpt CKPT --prompt "Once upon a time" --tokens 500 --top-k 1 --kv-device gpu|cpu` (and `NN_CUDA=0` for the CPU column); the batch with `--prompts "A|B|...|H" --tokens 200`. The GPT-2 checkpoint comes from `gpt2_import` (5.4). The untrained models come from `gpt_train --steps 1` with the sizes above, on tiny-shakespeare or, for the GPT-2 shape, on the TinyStories validation file with `--vocab 50257`; that file yields 13,731 tokens.

## 6.33 Fewer launches per generation step: fused kernels and a CUDA graph

Chapter 6.32 found a step with the GPU cache bound by its kernel launches: 123 per TinyStories token at about 10 µs each. Two changes cut the launches (section 4.10). A profile of the result then found a larger cost on the host, in the sampling.

- **Fusion** (`--gpu-steps fused`). The biases go into `kv_append`, GELU, and a new kernel for bias, residual and next LayerNorm. Launches per layer: 15 → 9.
- **A CUDA graph per decoding step** (`--gpu-steps graph`, the default). One graph launch per token instead of 75 kernel launches.
- **Top-k sampling without slow exponentials.** Top-k gives the tokens it drops a logit of −1e9. The softmax then computed `exp(-1e9 - max)` for each of them, which is exactly 0 in float. The MSVC library takes a slow path for every such underflow: 1.4 ms per token for GPT-2's 50,257 tokens. `softmax_row` now writes 0 without calling `exp` when the argument is below log(smallest denormal) − 2. Every result is the same as before.

**Setup.** As in 6.32: Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release; RTX 2000 Ada Generation (16 GB), CUDA 12.9; `lm_generate`, greedy (`--top-k 1`), fp32, best of two runs. Single sequence: "Once upon a time", then 500 tokens. Batch: 8 prompts, then 200 tokens each. "6.32" is the GPU column of 6.32. "plain" is the same launches as in 6.32, but with the sampling fix. The CPU column (`NN_CUDA=0`) also has the sampling fix.

| Model | 6.32 | plain | fused | graph | CPU | graph / 6.32 | graph / CPU |
|---|---|---|---|---|---|---|---|
| C256 L4, char | 1,396 | 1,461 | 2,005 | **2,111** | 2,390 | 1.51× | 0.88× |
| C384 L6, char | 933 | 931 | **1,080** | 1,065 | 698 | 1.14× | 1.53× |
| TinyStories C512 L8 (6.31) | 535 | 627 | 690 | **729** | 258 | 1.36× | 2.8× |
| C768 L8, char | 417 | 415 | 429 | **437** | 147 | 1.05× | 3.0× |
| GPT-2 shape C768 L12 | 237 | 266 | 280 | **289** | 97 | 1.22× | 3.0× |
| GPT-2 small | 163 | 211 | 218 | **224** | 75 | 1.37× | 3.0× |

| Batch of 8 | 6.32 | plain | graph | CPU | graph / 6.32 | graph / CPU |
|---|---|---|---|---|---|---|
| C256 L4 | 8,436 | 8,280 | **11,801** | 6,746 | 1.40× | 1.75× |
| C384 L6 | 5,508 | 6,156 | **7,322** | 2,345 | 1.33× | 3.1× |
| TinyStories | 1,845 | 2,900 | **3,173** | 849 | 1.72× | 3.7× |
| C768 L8 | 3,037 | 3,026 | **3,274** | 605 | 1.08× | 5.4× |
| GPT-2 shape | 998 | 1,576 | **1,691** | 374 | 1.69× | 4.5× |
| GPT-2 small | 402 | 883 | **925** | 276 | 2.3× | 3.4× |

(tokens per second; the batch counts the tokens of all 8 sequences.)

**Exactness.**

- **`test_cuda`:** compares the logits of all three variants (plain, fused, graph) over batched and single generation, past a full cache, with RoPE and with learned positions. They are equal bit for bit, in float and in double, and the graph replays 22 and 38 steps there. The GPU logits still agree with the CPU's to 0.001 of the allowed error.
- **Greedy text:** identical to the CPU's for TinyStories (400 and 1,000 tokens, past the window) and GPT-2 (400 tokens), single and in a batch of 8.

**One TinyStories token** (Nsight Systems, 200 tokens):

| | 6.32 | fused | graph |
|---|---|---|---|
| CUDA API calls for kernels | 123 launches | 75 launches | 1 graph launch (38 µs) |
| GPU busy | 0.94 ms | 0.88 ms | 0.88 ms |
| Step period (under the profiler) | — | 1.47 ms | 1.31 ms |
| of which on the host after the logits arrive | | | 0.29 ms (sampling, bookkeeping) |

For GPT-2 the graph step is 3.1 ms on the GPU. Before the sampling fix, the host then needed another 1.7 ms.

### Observations

1. **Launches were a smaller cost than 6.32 estimated.** Without them, a step still waits for the GPU and then for the host. Under Windows the driver queues launches and sends them in batches, so they partly overlap the GPU's work. Removing them gained most for the smallest model (C256: 1.45×, where a step's GPU work is shortest) and 3–5 % for the GPT-2-sized ones. C256 L4 is now within 12 % of the CPU for one sequence (6.32: half its speed); `auto` still keeps it on the CPU.
2. **The GPU work is now at the memory wall.** The four weight products of a TinyStories token read 118 MB of fp32 weights in 0.55 ms: 214 GB/s of the card's 224 GB/s. In fp32, only fewer bytes per weight would make a step faster: weights kept in bf16 for generation would halve that time, but would change the numbers (chapter 6.34 does this: 1.4× for GPT-2 small).
3. **The largest gain came from the host.** For GPT-2 one sequence was 211 instead of 163 tokens/s, and a batch of 8 was 883 instead of 402, because 8 sequences sample 8 times per step. A profile of a step on the GPU shows what waits on the host while the GPU is idle. The same fix also speeds up generation on the CPU, where the products take longer, so it matters less there.
4. **Same numbers by construction.** Each fused kernel computes the separate passes' formulas in the same order: `(y + b) + x`, the same LayerNorm sums in double, and GELU of `y + b`. The graph replays the same kernels. So the test can demand equality, not closeness.
5. **What the graph needs** (section 4.10):
   - all launches and cuBLAS calls on one stream while the step is recorded;
   - the step's buffers from a pool that belongs to the graph;
   - every per-step value in one uploaded table at a fixed address;
   - attention sized for all `block_size` rows.

   The graph is recorded again for each prompt, because the weights may have changed in between (samples during training). A failed recording falls back to plain launches.

Reproduce: `lm_generate --ckpt CKPT --prompt "Once upon a time" --tokens 500 --top-k 1 --kv-device gpu --gpu-steps plain|fused|graph`, and `NN_CUDA=0 ... --kv-device cpu` for the CPU; the batch with `--prompts "A|B|...|H" --tokens 200`. Models as in 6.32.

## 6.34 Generation with 16-bit weights

Chapter 6.33 left a decoding step on the GPU bound by memory bandwidth: its products read every fp32 weight once per step. `--gen-precision bf16|fp16` makes the fused and graph steps read a 16-bit copy of those weights instead (section 4.10). The copy covers the four products of each block and the head (with weight tying, the head is the embedding table). Each product rounds its input rows to the same format and sums in float. Everything else stays float: LayerNorm, attention and the KV cache, GELU, residuals and logits.

**Setup.** As in 6.33: Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release; RTX 2000 Ada Generation (16 GB, 224 GB/s), CUDA 12.9; `lm_generate --kv-device gpu`, graph steps (the default), greedy (`--top-k 1`), best of two runs. Single sequence: "Once upon a time", then 500 tokens. Batch: 8 prompts, then 200 tokens each. The fp32 column was measured again in the same session. "Same text" is the number of leading characters of the greedy output that equal the fp32 output.

| Model | fp32 | bf16 | fp16 | bf16 / fp32 | fp16 / fp32 | same text, bf16 | same text, fp16 |
|---|---|---|---|---|---|---|---|
| C256 L4, char | **2,077** | 2,010 | 1,989 | 0.97× | 0.96× | all 517 | all 517 |
| C384 L6, char | 1,241 | 1,376 | **1,394** | 1.11× | 1.12× | all 517 | all 517 |
| TinyStories C512 L8 (6.31) | 725 | **850** | 841 | 1.17× | 1.16× | 299 of 2,008 | all 2,008 |
| C768 L8, char | 455 | **647** | 624 | 1.42× | 1.37× | 150 of 517 | 150 of 517 |
| GPT-2 shape C768 L12 | 283 | **406** | **406** | 1.43× | 1.43× | all 517 | all 517 |
| GPT-2 small | 225 | **325** | 321 | 1.44× | 1.43× | 43 of 2,177 | all 2,177 |

| Batch of 8 | fp32 | bf16 | fp16 | bf16 / fp32 | fp16 / fp32 |
|---|---|---|---|---|---|
| C256 L4 | 10,412 | 12,254 | **13,268** | 1.18× | 1.27× |
| C384 L6 | 7,335 | **8,249** | 7,766 | 1.12× | 1.06× |
| TinyStories | 3,151 | 3,407 | **3,411** | 1.08× | 1.08× |
| C768 L8 | 3,395 | **4,529** | 3,939 | 1.33× | 1.16× |
| GPT-2 shape | 1,719 | 2,029 | **2,176** | 1.18× | 1.27× |
| GPT-2 small | 993 | 1,104 | **1,119** | 1.11× | 1.13× |

(tokens per second; the batch counts the tokens of all 8 sequences.)

**Exactness.**

- **`test_cuda`:** with a separate head, every product of the model is a `Linear` layer, so the CPU's mixed-precision path (`set_matmul_precision`) rounds the same operands. The GPU steps match it: relative L2 difference of the logits 6.0e-8 in bf16 and 4.3e-5 in fp16 (where the order of the sums flips a rounding of an input). Against fp32 weights the logits move by 2.4–2.7e-3 in bf16 and 2.9–3.4e-4 in fp16, with and without weight tying. Fused and graph steps give the same logits bit for bit, as in fp32.
- **Held-out loss** (`lm_eval --precision`, the first million tokens of the TinyStories validation file): 1.3001 nats/token in fp32, bf16 and fp16 alike, to four digits. `lm_eval` rounds the block products like the generation steps, but its tied head stays fp32.
- **Greedy text.** The GPT-2 and TinyStories outputs in bf16 stay fluent but leave the fp32 text early, at the first token where the two best logits are closer than the rounding. TinyStories: "it hit a tree and broke **a branch**" (fp32) against "it hit a tree and broke**. Lily was sad and scared**" (bf16). In fp16, with three more mantissa bits, both outputs equal fp32 over the whole run.

### Observations

1. **The gain follows the share of weight reading in a step.** From C768 on (GPT-2 shape, GPT-2 small) a step mostly reads weights, and 16 bits give 1.4×. GPT-2's step gets 1.4 ms shorter (4.4 → 3.1 ms), a bit more than reading 247 MB fewer at the 214 GB/s of 6.33 would save (1.15 ms). For the smaller models the fixed costs dominate: the host's sampling and bookkeeping, and the launches. C256 L4 gets slower, because each product adds a launch that rounds its input, and its matrices are too small to repay it.
2. **Batches gain less.** A batch of 8 reads the weights once per step as well, but samples 8 times on the host, so reading is a smaller share of the step. GPT-2 saves 0.8 ms per batch step, against 1.4 ms for one sequence. (Chapter 6.35 profiled it: the host's sampling took 3.7 ms per step; sampled in parallel, bf16 gains 1.25× in a batch.)
3. **fp16 is the better default for generation here.** It is as fast as bf16 and three bits more precise: the greedy outputs of GPT-2 and TinyStories equal fp32, and the logits move 8× less. Its narrower range does not matter in these products, whose inputs are LayerNorm outputs, attention outputs and GELU outputs. bf16 keeps float's range, which is what training needs (6.30), not generation. Both stay options: fp32 remains the default, so the logits match the CPU.
4. **The copy costs memory, not time.** The 16-bit weights sit next to the float ones on the GPU (+248 MB for GPT-2 small), because the embedding gather and the prefill still read float weights. They are rounded again on the GPU after each new prompt, in a few milliseconds for GPT-2 small, so samples taken during training see the current weights.

Reproduce: `lm_generate --ckpt CKPT --prompt "Once upon a time" --tokens 500 --top-k 1 --kv-device gpu --gen-precision fp32|bf16|fp16`; the batch with `--prompts "A|B|...|H" --tokens 200`; `lm_eval --ckpt ts30m.ckpt --text TinyStoriesV2-GPT4-valid.txt --max-tokens 1000000 --precision fp32|bf16|fp16`. Models as in 6.32.

## 6.35 Sampling a batch in parallel, and greedy in one pass

Chapter 6.34 found that a batch of 8 gained only 1.1× from 16-bit weights. A profile of one GPT-2 step (Nsight Systems, batch of 8, bf16) shows why: the GPU works 2.4 ms per step and the logits come back in 0.13 ms, but the host then spends about 4 ms before the next step starts. That time is the sampling: 3.7 ms per step for 8 sequences, measured with a timer around the loop, even with greedy decoding (`--top-k 1`). For each sequence `sample_token` selected the k best of 50,257 logits (`nth_element`), ran a softmax over all of them and summed the probabilities, one sequence after the other.

Two changes, neither of which changes a token (section 3.7, section 4.17):

- **Greedy in one pass.** With `top_k = 1` and a single largest logit, the answer is that token whatever the random number. `sample_token` finds it in one pass; ties and non-finite logits take the full path. The random number is still drawn.
- **The sequences of a step in parallel.** `generate_batch` draws each active sequence's random number in order, then samples the sequences on separate threads (`sample_token_u`, OpenMP, when there are at least $2^{16}$ logits in the step).

With greedy decoding, sampling now takes 0.26 ms per GPT-2 step instead of 3.7 ms. Top-k 40 takes 0.73 ms.

**Setup.** As in 6.34: Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release; RTX 2000 Ada Generation, CUDA 12.9; `lm_generate --kv-device gpu`, graph steps, greedy (`--top-k 1`) unless stated otherwise. Batch: 8 prompts, then 200 tokens each; single: "Once upon a time", then 500 tokens. "Before" is a build of master (6.34); before and after ran alternately, best of five each. The spread between runs was large, up to 2× for GPT-2's batch, so single runs are not comparable.

| Batch of 8 | before, fp32 | after, fp32 | before, bf16 | after, bf16 | after / before (bf16) |
|---|---|---|---|---|---|
| C256 L4, char | 11,851 | 12,406 | 13,515 | 13,759 | 1.02× |
| C384 L6, char | 7,397 | 7,049 | 8,130 | 8,210 | 1.01× |
| TinyStories C512 L8 | 3,178 | 4,346 | 3,634 | **5,310** | 1.46× |
| C768 L8, char | 3,382 | 3,436 | 4,391 | 4,353 | 0.99× |
| GPT-2 shape C768 L12 | 1,693 | 2,083 | 2,099 | **2,746** | 1.31× |
| GPT-2 small | 961 | 1,551 | 1,087 | **1,935** | 1.78× |
| GPT-2 small, top-k 40 | 935 | 1,467 | | | |

| Single sequence | before, fp32 | after, fp32 | before, bf16 | after, bf16 |
|---|---|---|---|---|
| TinyStories | 738 | 771 | 883 | **932** |
| GPT-2 small | 225 | 239 | 313 | **348** |

(tokens per second; the batch counts the tokens of all 8 sequences.)

**Same tokens.** The greedy outputs of GPT-2 and TinyStories (fp32 and bf16, single and batch) are byte-identical to those of 6.34. `test_lm` checks three things: greedy equals the argmax of 50 random rows with 5,000 logits, and draws the same random number as before; ties still give one of the tied tokens; and `generate_batch` with the parallel sampling gives the tokens of sampling the same steps one after the other, with top-k 50 and with greedy decoding.

### Observations

1. **The gain follows the vocabulary.** Sampling costs grow with the number of logits. The character models (65 tokens) did not change. In a batch, TinyStories (8,192 tokens) gained 1.4–1.5×, the GPT-2 shape model (13,731 tokens) 1.2–1.3× and GPT-2 small (50,257 tokens) 1.6–1.8×. A single sequence gains 4–11 %: it has no other sequences to sample in parallel, only the one-pass greedy.
2. **16-bit weights now pay off in a batch too.** After the change, bf16 is 1.25× fp32 for GPT-2's batch (6.34: 1.11×), because the host no longer hides the shorter GPU time. A step now takes about 3.2 ms: the model call 2.9 ms (2.4 ms of it on the GPU) and the sampling 0.26 ms.
3. **What is left on the host.** About 0.5 ms of the model call is not GPU work: copying 1.6 MB of logits into pageable host memory and splitting them into one tensor per sequence. Chapter 6.36 copies them through pinned memory and, for greedy decoding, picks the token on the GPU.
4. **The CPU path gains a little.** With `NN_CUDA=0 --kv-device cpu`, GPT-2's batch of 8 runs at about 320 instead of 290 tokens/s, because the weight products dominate there.

Reproduce: as in 6.34 (`lm_generate ... --prompts "A|B|...|H" --tokens 200 --top-k 1 --kv-device gpu --gen-precision fp32|bf16`), with a build of each version.

## 6.36 Greedy tokens picked on the GPU, logits through pinned memory

Chapter 6.35 left about 0.5 ms of a GPT-2 batch step on the host after the GPU had finished. Timers around that part of one step (batch of 8, bf16, greedy) measured 2.25 ms waiting for the GPU, then 0.18 ms to copy the 1.6 MB of logits into pageable memory and 0.22 ms to split them into one tensor per sequence. The split copied every row twice: once into a new tensor and again when that tensor was put into the result.

Three changes (section 3.7, section 4.17):

- **Pinned memory.** The logits are copied from the GPU into a page-locked buffer that the model keeps (`cudaHostAlloc`), not into pageable memory, which the driver copies through its own staging buffer. The rows are then copied out once each, on parallel threads, and moved into the result.
- **The greedy token on the GPU.** With `top_k = 1` and no repetition controls, `generate` and `generate_batch` ask the model for the token instead of the logits (`continue_generation_greedy`, `continue_generation_batch_greedy`). A kernel (`argmax_rows`, one block per sequence) finds the first index of each row's largest logit, the same rule as `sample_token_u`'s one-pass path, and only 4 bytes per sequence come back. Where that maximum is tied, or a logit is not finite, the kernel returns -1: then all logits are copied back and that sequence takes the general path, as before. The random number is drawn either way.
- **Only where it pays.** A step with fewer than $2^{15}$ logits in all (the character models: 8 × 65) keeps the host's one pass. There, one more kernel launch cost more than it saved (1–5 % slower in a first measurement). A full cache with learned positions is rebuilt by the usual path; with RoPE the window slides as before.

**Setup.** As in 6.35: Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release; RTX 2000 Ada Generation, CUDA 12.9; `lm_generate --kv-device gpu`, graph steps, greedy (`--top-k 1`) unless stated otherwise. Batch: 8 prompts, then 200 tokens each; single: "Once upon a time", then 500 tokens. "Before" is a build of master (6.35); before and after ran alternately, best of five each. The batch rows come from a second run after the $2^{15}$ limit was added; the single-sequence and top-k rows from the first, which the limit does not change except for TinyStories' single sequence (8,192 logits), where neither version was faster.

| Batch of 8, greedy | before, fp32 | after, fp32 | before, bf16 | after, bf16 | after / before (bf16) |
|---|---|---|---|---|---|
| C256 L4, char | 12,005 | 12,274 | 12,707 | 13,682 | 1.08× |
| C384 L6, char | 7,305 | 6,937 | 8,113 | 8,033 | 0.99× |
| C768 L8, char | 3,198 | 3,374 | 4,211 | 4,340 | 1.03× |
| TinyStories C512 L8 | 4,378 | 4,766 | 5,133 | **5,707** | 1.11× |
| GPT-2 small | 1,537 | 1,824 | 1,975 | **2,420** | 1.23× |

| Other cases | before, fp32 | after, fp32 | before, bf16 | after, bf16 |
|---|---|---|---|---|
| GPT-2 shape C768 L12, batch | 2,002 | 2,195 | 2,735 | 2,923 |
| GPT-2 small, single | 238 | 248 | 354 | **372** |
| TinyStories, single | 775 | 778 | 940 | 939 |
| GPT-2 small, batch, top-k 40 | 1,437 | 1,522 | 1,805 | 1,876 |
| TinyStories, batch, top-k 40 | 4,183 | 4,227 | 4,890 | 4,943 |

(tokens per second; the batch counts the tokens of all 8 sequences. The character models' differences are within the spread between runs.)

**Same tokens.** The outputs of GPT-2 and TinyStories (fp32 and bf16; batch and single greedy, and top-k 40 with a fixed seed) are byte-identical to those of master. `test_cuda` checks two things. First, `argmax_rows` against the CPU's greedy rule on 105 rows of 1 to 50,257 logits, 37 of which must go to the general path: ties in one thread's part, in neighbouring threads and far apart, NaN, ±infinity and all values equal. Second, that `generate_batch` and `generate` with the GPU's greedy steps give the same tokens and draw the same random numbers as without them: learned positions, RoPE past the window, with and without the graph, and a model whose logits are all tied.

### Observations

1. **The gain is the host work it removes.** For GPT-2's batch it removes the 1.6 MB copy, the split and the 0.26 ms of sampling: about 0.65 ms of a 4 ms step, which matches 1.2×. A single sequence gains 4–5 %. For top-k sampling only the copy is faster: 1–5 %.
2. **What is left.** A GPT-2 batch step now takes about 3.3 ms, of which the GPU works about 2.3 ms. Most of the rest comes before the launch (uploading the step's ids and positions, about 0.1 ms) and from the host and the GPU taking turns: the host chooses the next token only after the GPU has finished, and the GPU waits for that token. Overlapping the two would need the next step's input before the token is known, which greedy and sampled decoding do not give.
3. **Top-k sampling could move to the GPU too.** Selecting the k largest logits on the GPU would also leave only k values per sequence to copy. With top-k 40 the host now spends about 0.7 ms per GPT-2 batch step on sampling (6.35); a GPU selection would bring top-k close to the greedy speed. Chapter 6.37 does this.

Reproduce: as in 6.35, with a build of each version.

---

## 6.37 Top-k candidates selected on the GPU

Chapter 6.36 left top-k sampling on the host: every step copied all logits back (1.6 MB for GPT-2's batch of 8), and the host selected the k largest of 50,257 per sequence, computed a softmax over all of them and drew a token. With top-p on top it also sorted all 50,257 probabilities.

**What changed** (section 3.7, section 4.17):

- **The k-th largest logit on the GPU.** A kernel (`top_k_rows`, one block of 1,024 threads per sequence) finds the exact k-th largest logit by radix select. Each logit gets an unsigned key that orders like the value (−0 counts as +0). The key of the k-th largest is then fixed one byte at a time, from the top, by a 256-bin histogram of the logits that match the bytes fixed so far: four passes for float, eight for double. A last pass collects every logit at least as large, the k largest and any ties with the k-th.
- **Only the candidates come back.** Their ids and logits come back in one copy (room for k + 128 per sequence: about 11 KB for k = 40 and 8 sequences instead of 1.6 MB) and are sorted by id on the host. With 1 < k ≤ 1024 and no repetition controls, `generate` and `generate_batch` ask for these candidates (`continue_generation_top_k`, `continue_generation_batch_top_k`). The same conditions as the greedy steps apply: the cache on the GPU and at least $2^{15}$ logits in the step.
- **The same token from the candidates alone.** `sample_top_k_u` runs `sample_token_u`'s steps after the top-k cut over the candidates in id order: the maximum, the exponentials, their sum, the top-p sort and the draw. In the full computation every other logit is set to −1e9, and `softmax_row` gives it exactly 0 (its exponent is below the underflow cut). Adding exact zeros changes no sum and no running total, so the token is the same for every random number. A sequence falls back to the full path when the GPU finds a logit that is not finite, or more than k + 128 candidates through ties. It also falls back when the temperature is so high that −1e9 keeps some probability (`top_k_exact`). Then all logits come back through pinned memory, as in 6.36.

**Setup.** As in 6.36: Windows 11, Xeon w3-2535 (20 threads), MSVC 19.44 Release; RTX 2000 Ada Generation, CUDA 12.9; `lm_generate --kv-device gpu`, graph steps, temperature 0.8. Batch: 8 prompts, then 200 tokens each; single: "Once upon a time", then 500 tokens. "Before" is a build of master (6.36); before and after ran alternately, best of five each.

| GPT-2 small | before, fp32 | after, fp32 | before, bf16 | after, bf16 | after / before (bf16) |
|---|---|---|---|---|---|
| batch, top-k 40 | 1,472 | 1,799 | 1,933 | **2,390** | 1.24× |
| batch, top-k 50, top-p 0.9 | 1,068 | 1,821 | 1,441 | **2,386** | 1.66× |
| single, top-k 40 | 224 | 247 | 321 | **375** | 1.17× |
| batch, greedy (unchanged path) | 1,812 | 1,844 | 2,462 | 2,460 | 1.00× |

| TinyStories C512 L8 | before, fp32 | after, fp32 | before, bf16 | after, bf16 |
|---|---|---|---|---|
| batch, top-k 40 | 4,227 | 4,576 | 5,079 | **5,563** |
| batch, top-k 50, top-p 0.9 | 3,821 | 4,692 | 4,336 | **5,569** |
| single, top-k 40 | 754 | 761 | 880 | 877 |
| batch, greedy (unchanged path) | 4,838 | 4,787 | 5,659 | 5,679 |

(tokens per second; the batch counts the tokens of all 8 sequences. The character model C256 L4 with top-k 40, 8 × 65 logits per step, keeps the host path: 12,380 vs 12,267 in fp32 and 13,665 vs 13,458 in bf16, within the spread between runs. TinyStories' single sequence has 8,192 logits per step, below $2^{15}$, and also keeps the host path.)

**Same tokens.** The outputs of GPT-2 and TinyStories (fp32 and bf16) are byte-identical to those of master in four cases with fixed seeds: a batch with top-k 40, a batch with top-k 50 and top-p 0.9, a single sequence with top-k 40, and a batch with top-k 5 at temperature 1.3. `test_cuda` (float and double) checks two things. First, `top_k_rows` against `nth_element` on 189 rows of 3 to 50,257 logits with k from 2 to 300: many ties with the k-th, a k-th largest of +0 and −0, NaN, −infinity and all values equal; 66 rows must give no candidates. On the rows that have candidates, `sample_top_k_u` matches `sample_token_u` for 5,904 random numbers at temperatures 0.7, 1 and 1.5, with and without top-p. Second, `generate_batch` and `generate` give the same tokens and draw the same random numbers with and without the GPU's candidates. This covers learned positions, RoPE past the window, with and without the graph, top-p, and a model whose logits are all tied (every step falls back).

### Observations

1. **Top-k now runs at the greedy speed.** For GPT-2's batch, top-k 40 (2,390 tokens/s) and top-p (2,386) are within 3 % of greedy (2,460). The selection kernel and the small copy cost about as much as `argmax_rows` and its copy. What remains is the turn-taking between host and GPU described in 6.36.
2. **Top-p gains the most.** Before, it sorted all 50,257 probabilities of every sequence on the host. Now it sorts about k of them: 1.66× for GPT-2 in bf16, 1.7× in fp32.
3. **Pure temperature sampling (`--top-k 0`) still copies everything.** Without a k, every logit can be drawn, so all of them are needed. A GPU softmax with the draw on the GPU would avoid the copy, but it would sum in a different order and change the tokens. It is not done here.

Reproduce: as in 6.36, with a build of each version, for example `lm_generate --ckpt gpt2.ckpt --prompts "…|…" --tokens 200 --top-k 40 --kv-device gpu --gen-precision bf16`.

---

## 6.38 A fixed request set for the chat models (M6 phase 5)

**What changed.** Until now every chat experiment was scored on its own test data: exact match on synthetic tasks (6.15, 6.22), loss on Dolly test conversations (6.23–6.25), chrF and repetition on the Korean test answers (6.26, 6.27). These numbers cannot be compared across models or languages. `eval/requests_en.jsonl` and `eval/requests_ko.jsonl` now hold the same 100 requests in both languages, written for this repository: 30 facts, 10 arithmetic, 20 format, 15 rewrite, 10 classify and 15 open. Each has a reference answer, and 83 have automatic checks: texts the answer must contain (groups of alternatives), texts that make it wrong, and a word limit (format in 5.4, "Request sets"). `lm_chat --eval-set` answers them greedily and gives each answer one of four verdicts: *correct*, *partly*, *wrong*, or *unchecked* for the 17 open requests (15 open, plus two format requests with only a word limit). The score is (correct + partly / 2) / checked. `--report-out` writes the result with the checkpoint, the decoding settings, the command and an FNV-1a fingerprint of the set. `--check-set` checks that every reference passes its own checks; ctest runs it on both files.

**Setup.** Windows 11, Xeon w3-2535, MSVC 19.44 Release, CPU build with 20 threads, float32. All runs use greedy decoding with at most 128 tokens and batches of 32 requests, and take 9–37 s each. Set fingerprints: English `daa41822faf3760a`, Korean `6b0b80bb15e0f8b9`. The checkpoints are those of earlier chapters: GPT-2 small after SFT on English Dolly (6.23) and on the synthetic tasks (6.22), GPT-2 small after the same SFT in Korean (6.24), and KoGPT2 after Korean SFT (6.25), also with the repetition controls of 6.26 (`--repetition-penalty 1.2 --no-repeat-ngram 4`).

| Model (set) | correct | partly | wrong | score | fact | arith. | format | rewrite | classify | unfinished | chrF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 Dolly SFT (en) | 17 | 2 | 65 | **0.214** | 8 / 30 | 0 / 10 | 4 + 2 / 19 | 1 / 15 | 4 / 10 | 8 | 35.4 |
| GPT-2 synthetic-task SFT (en) | 1 | 0 | 82 | 0.012 | 0 / 30 | 0 / 10 | 1 / 18 | 0 / 15 | 0 / 10 | 0 | 3.5 |
| GPT-2 Dolly SFT in Korean (ko) | 6 | 1 | 78 | 0.076 | 0 / 30 | 0 / 10 | 1 + 1 / 20 | 1 / 15 | 4 / 10 | 43 | 15.9 |
| KoGPT2 SFT (ko) | 16 | 3 | 65 | **0.208** | 7 / 30 | 0 / 10 | 4 + 2 / 19 | 1 + 1 / 15 | 4 / 10 | 13 | 20.0 |
| KoGPT2 SFT + repetition controls (ko) | 15 | 3 | 66 | 0.196 | 7 / 30 | 0 / 10 | 5 + 2 / 19 | 1 + 1 / 15 | 2 / 10 | 0 | 21.3 |

The category columns give correct (+ partly) out of the checked answers; a format request with only a word limit counts as checked when the answer is too long, so 83–85 answers are checked per run. *Unfinished* answers reached 128 tokens without the end token. chrF is the mean over all 100 answers, the open ones included, against the one reference.

**How far the automatic verdicts can be trusted.** Claude read all 83 checked answers of the English Dolly model and of KoGPT2 with the controls and judged each against the request. It disagreed with three verdicts in each set, and every disagreement was a *correct* that should have been *partly* or *wrong*. In two cases the answer repeated the request: "The meeting was moved from Monday to Wednesday…" for "summarize" (rewrite-11, in both languages). In the others it named the right word next to wrong ones: "Einstein and Gottfried Wilhelm Leibniz in 1872", "0.5 or 0.25 is the size of a football field", and a list of sea animals that includes koalas and polar bears. No answer was judged too harshly. Writing the checks against the first runs found four weak checks, which were fixed before the numbers above:
- `apple` matched although capital letters were asked for; this led to `case_sensitive`.
- `that` was listed as a rhyme of "cat" and matched an unrelated "that".
- `꿀` (honey) matched inside `꿀벌` (bee), which is in the request.
- In some classify requests, an answer that repeated the request's wrong option ("책상은 동물입니다", the desk is an animal) passed. Those requests now exclude it.

`--check-set` now lists the include groups that the request itself already meets: 15 per language, mostly classify and yes/no requests whose options are in the question. There, only the excludes keep an answer from passing by repeating the question.

**Observations.**

1. **The same requests separate the models as the earlier chapters did.** In Korean, GPT-2 after Korean SFT scores 0.076 and leaves 43 of 100 answers unfinished. KoGPT2 scores 0.208, about what English GPT-2 scores on the English requests (0.214). This is the conclusion of 6.24 and 6.25, measured now with one score instead of losses per answer that differ by tokenizer. GPT-2 after the synthetic tasks answers almost nothing (0.012): SFT on six string tasks gives no general ability.
2. **Facts and arithmetic are where the 124 M models fail.** A quarter of the facts are right for English GPT-2 and for KoGPT2: the capitals of France and Korea and the largest ocean in both languages. Mercury, the boiling point and Leonardo da Vinci are wrong in both. GPT-2 in Korean gets no fact right. No arithmetic request is right in either language, and rewrites (plural, past tense, negation) fail almost always. The answers have the right form and the wrong content, as 6.23 and 6.25 found by reading.
3. **The repetition controls fix the form, not the content.** With the controls of 6.26, KoGPT2 leaves no answer unfinished (13 before), and chrF rises from 20.0 to 21.3. The score moves from 0.208 to 0.196: one request is 1.2 points, so the two runs differ by one or two requests (two classify answers lost, one format answer gained). This is the same finding as in 6.26, now on requests with checked answers.
4. **What a difference must be to count.** With about 84 checked answers, one request moves the score by 1.2 points, and the checks are too generous in about 3 of 83. Differences below about 0.05 (four requests) should not be read as a change. The set is a fixed yardstick for the next steps (domain SFT, DPO) and will grow with them. It does not replace reading the answers.

Reproduce: for each checkpoint, `lm_chat --ckpt CKPT --eval-set eval/requests_en.jsonl` (or `requests_ko.jsonl`) `--max-tokens 128 --report-out R.json --answers-out A.jsonl`, plus the decoding options of the row. `lm_chat --eval-set FILE --check-set` checks a set after editing.

---

## 6.39 SFT on synthetic skill instructions, measured on the request set

**What changed.** On the request set of 6.38, GPT-2 after Dolly SFT got no arithmetic request right, 1 of 15 rewrites and 4 of 10 classifications. `tools/skill_tasks.py` writes synthetic English instructions for exactly these skills: arithmetic, word problems, answer formats (one word, yes/no, only the number, capital letters, a comma list), lists, rewrites (irregular plurals and past tenses, tense, negation, questions, opposites, spelling, word order, alphabetical order, numbers and number words) and classification (sentiment, odd one out, even/odd, the bigger decimal, state of matter). The templates use other words than the request set, and the request set's own items are excluded. No training request mentions 7 + 5, mouse, go, "recieve" or the open door. A score on the request set therefore measures whether the skill transfers, not whether the answer was memorized.

**Data.** 8,000 training, 300 validation and 600 test conversations, seed 1. By family the training file has 2,765 arithmetic, 2,427 word problems, 1,708 formats, 240 lists, 1,942 rewrites and 1,354 classifications. Arithmetic and word-problem requests of the test file never occur in training. The smaller families have only tens to hundreds of distinct requests, so they are drawn in every file and their test accuracy measures fit.

**Runs.** CUDA build on the machine of 6.38 (RTX 2000 Ada, CUDA 12.9), float32. Both runs start from the Dolly SFT checkpoint of 6.23: `gpt_train --init-from en.ckpt --chat TRAIN --chat-val skills_val.jsonl --block 256 --batch 8 --steps 1500 --lr 5e-5 --warmup 50 --eval-every 250 --eval-batches 16`. They ran at about 4,000 tokens/s and took 15–16 minutes each. The validation loss fell until the last step in both runs, so the saved checkpoint is that of step 1,500.

- **A:** the Dolly training conversations of 6.23 and the skill conversations, shuffled together (17,999 conversations; 1,500 steps are 0.67 epochs)
- **B:** the skill conversations only (1.5 epochs)

The request set was scored as in 6.38 (CPU build, greedy, 128 tokens). The skill test file was scored by exact match with `lm_chat --eval`. The Dolly test loss is that of 6.23 (`--steps 0`, 500 test conversations).

| | Dolly SFT (6.23) | A: Dolly + skills | B: skills only |
|---|---|---|---|
| **Request set score** | 0.214 | **0.382** | 0.361 |
| fact (correct of 30) | 8 | 9 | 7 |
| arithmetic (of 10) | 0 | 0 | 2 |
| format (correct + partly / checked) | 4 + 2 / 19 | 7 + 1 / 20 | 7 + 1 / 18 |
| rewrite (of 15) | 1 | 10 | 8 + 1 |
| classify (of 10) | 4 | 6 | 5 |
| unfinished answers (of 100) | 8 | 5 | 0 |
| chrF of the 15 open answers | 15.7 | 16.9 | 10.2 |
| Skill test, exact match (600) | 1.2 % | 57.7 % | 69.0 % |
| held-out arithmetic (123) | 0 | 1 | 26 |
| held-out word problems (89) | 0 | 8 | 34 |
| **Dolly test loss** (nats per answer token) | 2.654 | 2.714 | **3.690** |

**Observations.**

1. **Rewrites and formats transfer; the words were never in the training data.** After run A the model answers "The past tense of go is went.", "She walked to school.", "I do not like coffee.", "Are you tired?", "The door is closed.", "receive", "21" and "Fifteen.". None of these requests or words was a training example. It learned the form of each task, and the content (went, receive, closed) comes from what GPT-2 already knew. Run B also gets "mice". Classification gains two requests, among them "17 is an odd number." and "0.5 is bigger.".
2. **Arithmetic does not transfer, it is only imitated.** Run A answers every arithmetic request in the trained form with a wrong number: "7 plus 5 is 9.", "6 times 7 is 16.", "Half of 50 is 50.". On the held-out arithmetic it is right 1 time in 123. Run B saw 2.3 times as many arithmetic examples (35 % of its rows against 15 % in A) and gets 26 of 123 held-out sums and 2 of 10 on the request set: "6 times 7 is 42." and "There are 36 eggs in 3 boxes.". A 124 M model fine-tuned for 1,500 steps learns the answer format at once, but the arithmetic itself only slowly, if at all. The chrF of the arithmetic answers rose from 25.8 to 75.2 with no right result: chrF rewards the form, not the number.
3. **Mixing keeps the Dolly skills; skills alone wipe them out.** A's Dolly test loss rises by 0.06 nats. B's rises by 1.04 nats. B answers every open request in a few words ("Dog." as a story title, "Hi, I'm Tom."), and its open-answer chrF falls from 15.7 to 10.2. The fact score does not move (8, 9, 7 of 30): SFT on skills adds no knowledge, as SFT on Dolly did not (6.23).
4. **What the checks missed.** Read against the answers, the automatic verdicts were again too generous in a few cases. Run A's summary repeated the request (rewrite-11), as in 6.38. In run B, "RIVER." passed as a sentence with the word river, and "Pig, sheep and fish." passed as three sea animals. The list family scores 0 of 19 by exact match in both runs, although the answers are valid lists ("Carrots, peas and onions."). A list request has many right answers, which is why the request set checks lists by alternatives instead.

The best of the three for a general assistant is A: almost twice the request-set score of the Dolly model for a small loss on Dolly. Arithmetic needs another approach than a few thousand examples, for example far more examples, a larger model, or a tool that computes. The next data step remains the domain SFT of M6 step 3, measured the same way.

Reproduce: `python tools/skill_tasks.py skills --seed 1`, shuffle `skills_train.jsonl` with `dolly_train.jsonl` of 6.23 for run A, then the `gpt_train` command above with each training file, then `lm_chat --ckpt gpt.ckpt --eval-set eval/requests_en.jsonl --max-tokens 128` and `lm_chat --ckpt gpt.ckpt --eval skills_test.jsonl --max-tokens 48`.

---

## 6.40 A calculator the model calls while it writes

**What changed.** In 6.39 the model learned to answer arithmetic in the trained form with a wrong number ("7 plus 5 is 9."). Here the model leaves the computation to a program. Its training answers write every result as a call, in the notation of the GSM8K solutions:[^gsm8k] "7 plus 5 is <<7+5=12>>12.". At answer time, `lm_chat --calculator` pauses generation when the answer so far ends with an open call "<<expr=". It then computes the expression and appends the result and ">>" as tokens, and the model goes on writing: it copies the result once more and finishes the sentence. The calls are removed from what is printed and scored ("7 plus 5 is 12."). The calculator knows numbers, + − × ÷, powers, parentheses and square roots, nothing else (`include/nn/data/calculator.h`, flow in chapter 8.37). Generation pauses at every token that contains "=". The paused answers continue in one new batch, each re-read from its prompt. An "=" outside a call, or a call that is no expression, leaves the answer to the model.

**Data and run.** `tools/skill_tasks.py --calculator` writes the files of 6.39 with the same random draws, so the requests are the same. The only change is that the 2,756 arithmetic and word-problem answers of the training file carry a call. Mixed with the Dolly conversations in the same order as run A of 6.39, the training file differs from A's only by these calls. The run is A's: same checkpoint of 6.23, CUDA build, 1,500 steps, lr 5e-5, block 256, batch 8, 906 s at 4,044 tokens/s. The validation loss was again lowest at the last step. The model was scored twice, with the calculator and without it. Without it, the model writes the result of its own calls ("<<7+5=9>>9").

| | Dolly SFT (6.23) | A: skills (6.39) | C: skills with calls, calculator on | C, calculator off |
|---|---|---|---|---|
| **Request set score** | 0.214 | 0.382 | **0.494** | 0.388 |
| arithmetic (of 10) | 0 | 0 | **9** | 1 |
| fact (of 30) | 8 | 9 | 9 | 8 |
| format (correct + partly, of 20) | 4 + 2 | 7 + 1 | 8 + 1 | 8 + 1 |
| rewrite (of 15) | 1 | 10 | 10 + 1 | 10 + 1 |
| classify (of 10) | 4 | 6 | 5 | 5 |
| unfinished answers (of 100) | 8 | 5 | 4 | 4 |
| calculator results appended | — | — | 10 | — |
| Skill test, exact match (600) | 1.2 % | 57.7 % | **90.5 %** | 60.0 % |
| held-out arithmetic (123) | 0 | 1 | **113** | 4 |
| held-out word problems (89) | 0 | 8 | **89** | 15 |
| Dolly test loss (nats per answer token) | 2.654 | 2.714 | 2.714 (the same weights) | 2.714 |

**Observations.**

1. **The model learned when to call, not how to compute.** With the calculator, 9 of the 10 arithmetic requests are right, among them "123 plus 456 is 579." and "There are 36 eggs in 3 boxes.". The request-set operands were never trained, and the eggs request has other words than the training templates. Without the calculator the same weights get 1 of 10. "Half of 50 is 25." is right either way. The 211 calls on the skill test and the 10 on the request set were all valid expressions. The only arithmetic request left wrong is "I have 3 apples and buy 4 more. How many apples do I have?". The model answers "You have 3 apples." without a call: training asked "gets 4 more", never "buy". The calculator helps only where the model recognizes a computation.
2. **The remaining errors are copying errors.** Ten of the 123 held-out sums fail with the calculator on. Seven copy a three-digit operand wrongly into the call ("902 minus 681 is <<902-651=251>>"), and one copies the result wrongly after it ("<<352+939=1291>>951"). The other two compute a square root as "<<64/2=32>>" or break off the call ("<<sqrt>>"). The calculator is always right; what fails is the 124 M model's copying of numbers it has seen once, the same weakness as in 6.22.
3. **The call does not make the model's own arithmetic better.** Without the calculator, the held-out sums are right 4 times in 123 against 1 for A: writing the expression first ("<<6*7=") does not help the model find 42 (it writes 30). The answer form was learned in both runs. The computation is what the program supplies.
4. **Nothing else was lost.** The Dolly test loss is that of A to the third decimal (2.7135 against 2.7144), and the other categories move by one request each way. Classify loses "0.5 is bigger." to "0.25 is bigger.", format gains "12" for the months of a year, and one fact answer turns wrong. Answers without calls are the same with and without `--calculator`. Of the 10 answers with a call, 9 changed (in "Half of 50" the model's own result was already right), and fact-26 ("The square root of 81 is 9.") is one of them.

A tool turns a skill the model cannot learn at this size into one it only has to recognize and copy. For the assistant of M6, other tools fit the same loop: a call the model writes, a result the program appends.

Reproduce: `python tools/skill_tasks.py calc --seed 1 --calculator`, the training file of run A in 6.39 with `calc_train.jsonl` in place of `skills_train.jsonl`, the `gpt_train` command of 6.39 with `--chat-val calc_val.jsonl`, then `lm_chat --ckpt gpt.ckpt --eval-set eval/requests_en.jsonl --max-tokens 128 --calculator` and `lm_chat --ckpt gpt.ckpt --eval calc_test.jsonl --max-tokens 48 --calculator`, each also without `--calculator`.

## 6.41 The same skills and calculator in Korean, on KoGPT2

**What changed.** 6.39 and 6.40 taught the English GPT-2 Dolly model skills and calculator calls. This section repeats both on the Korean assistant: KoGPT2 after Korean Dolly SFT (6.25), scored on the Korean request set of 6.38. `tools/skill_tasks.py --lang ko` writes the same six families with Korean templates and words. Particles follow the word before them (은/는, 이/가, 을/를, 와/과); after a number they follow its Sino-Korean reading ("7은", "0.4가"). The request set's own items are excluded as in English: no training request is one of the 100 Korean requests, and none uses their operands, words or sentences (7 + 5, '야옹', '어의없다', '하나 둘 셋', the open door). An answer with a call reads "7 더하기 5는 <<7+5=12>>12입니다.".

**Data.** 8,000 training, 300 validation and 600 test conversations, seed 1. The training file has 1,560 arithmetic, 1,280 word problems, 1,648 formats, 263 lists, 1,887 rewrites and 1,362 classifications. Each was mixed with the 9,999 Korean Dolly training conversations of 6.24 in the order of 6.39 (17,999 conversations). Without `--lang` the tool writes the English files of 6.39 and 6.40 byte for byte.

**Runs.** CUDA build, the machine of 6.38. Both runs start from the KoGPT2 SFT checkpoint of 6.25 with the command of 6.39 (1,500 steps, lr 5e-5, block 256, batch 8), at 4,065 tokens/s, 15–16 minutes each. The validation loss was lowest at the last step in both. A uses the skill files without calls, C those with calls. Scoring is that of 6.39 and 6.40: the request set greedy with 128 tokens, the skill test by exact match with 48, C with and without `--calculator`. The Korean Dolly test loss is measured on the 500 test conversations of 6.24 with windows of 256 (`--steps 0`).

**A fault in the calculator, found here.** The first Korean scoring with the calculator got 2 of 123 held-out sums right with 211 valid calls. Two things in KoGPT2's tokenizer broke the loop of 6.40:

- **A space in front of the result.** Its Metaspace pre-tokenizer (section 3.3) puts "▁" in front of every text it encodes, so the result encoded alone read " 196/14= 14>>". Training had shown "=14>>", and the model went on with " 14개씩".
- **A merged token.** KoGPT2 has the token "=1". When the model wrote it, the answer never ended in "=", so no result was appended.

The loop now encodes the result after a character whose tokens it drops, and keeps the tokens only if the answer then reads exactly as the text followed by the result. A token that holds the call's '=' and more is replaced by its text up to the '='. `test_lm` checks both with a small Metaspace tokenizer that has a "=1" token. GPT-2's byte-level tokenizer adds no space and splits "=" from digits, so the English answers of 6.40 are the same byte for byte with the fixed program. The numbers below are those of the fixed program; only C with the calculator changed.

| | KoGPT2 SFT (6.25, 6.38) | A: skills | C: skills with calls, calculator on | C, calculator off |
|---|---|---|---|---|
| **Request set score** | 0.208 | 0.274 | **0.345** | 0.262 |
| arithmetic (of 10) | 0 | 1 | **7** | 0 |
| fact (of 30) | 7 | 8 | 8 | 8 |
| format (correct + partly, of 20) | 4 + 2 | 5 + 1 | 5 + 1 | 5 + 1 |
| rewrite (correct + partly, of 15) | 1 + 1 | 3 + 1 | 3 + 1 | 3 + 1 |
| classify (of 10) | 4 | 5 | 5 | 5 |
| unfinished answers (of 100) | 13 | 6 | 5 | 5 |
| calculator results appended | — | — | 12 | — |
| Skill test, exact match (600) | 0.5 % | 53.7 % | **82.7 %** | 53.8 % |
| held-out arithmetic (123) | 0 | 9 | **98** | 4 |
| held-out word problems (91) | 0 | 3 | **87** | 8 |
| Korean Dolly test loss (nats per answer token) | 3.628 | 3.763 | 3.758 (the same weights) | 3.758 |

**Observations.**

1. **The calculator transfers to Korean; the other skills hardly do.** With the calculator, 7 of the 10 Korean arithmetic requests are right (English 9), and held-out word problems 87 of 91. The rewrites that rose from 1 to 10 of 15 in English rise only from 1 + 1 to 3 + 1 in Korean. Negation and questions ("나는 커피를 좋아하지 않는다.", "너는 피곤하니?") are new. Past tense, opposites, spelling, word order and number words still fail, even though the same families reach 74 % on the skill test. A Korean rewrite changes a verb ending in a sentence the model has not seen. English rewrites mostly change one word in a fixed frame, so the trained frame carries over.
2. **The three wrong arithmetic answers show the limits of 6.40 again.** "123 더하기 456" is called as "<<128+456=": an operand copied wrongly. The apples ("4개를 더 샀습니다") and eggs ("세 상자에는") requests use wording that the training templates (받았습니다, 봉지에 담긴) never had. The model writes "사과 1개는 <<2+4=6>>6개입니다." for the first and "4개" without a call for the second.
3. **Copying is worse in Korean.** 25 of the 123 held-out sums fail with the calculator (English 10). 17 copy an operand wrongly into the call. 8 are square roots that the model writes as a halving ("<<64/2=32>>"): only 1 of the 9 square roots is right, against 42 trained examples. In 4 word problems the result is right but the request was restated with a wrong number ("266 빼기 91은 <<266-87=179>>179입니다.").
4. **The cost on Dolly is twice the English one.** The Korean Dolly test loss rises by 0.13 nats (English 6.39: 0.06), with the same mix ratio. KoGPT2's tokens are words and parts of words, so the 8,000 short skill answers are a larger share of the trained tokens. Calls do not change it (3.758 against 3.763).

The calculator is the skill that carries over between languages: the model only has to recognize that a computation is asked for and copy the numbers. Skills that need the model to write new Korean sentences need more than templates at this size.

Reproduce: `python tools/skill_tasks.py skko --lang ko --seed 1` and `python tools/skill_tasks.py skko_calc --lang ko --seed 1 --calculator`. Make the training files as in 6.39, with the Korean Dolly `ko_train.jsonl` in place of `dolly_train.jsonl`. Then run the `gpt_train` command of 6.39 with `--init-from` the KoGPT2 SFT checkpoint of 6.25 and the matching `--chat-val`, followed by `lm_chat --eval-set eval/requests_ko.jsonl --max-tokens 128` and `lm_chat --eval skko_calc_test.jsonl --max-tokens 48`, each with and without `--calculator`.

## 6.42 Wider calculator data: square roots and wording learned, copying not

**What changed.** In 6.40 and 6.41 three things were left wrong with the calculator on. The models copied operands wrongly into the call (7 of 123 held-out sums in English, 17 in Korean). They wrote square roots as a halving ("<<64/2=32>>"; only 1 of 9 right in Korean). And they missed word problems worded differently from the templates ("buy", "세 상자에는"). `tools/skill_tasks.py --arith wide` changes only the arithmetic and word-problem generators, against each of these:

- **More copying.** Arithmetic weight 3 → 4 and word problems 2 → 3 (of 13 → 15). Sums have three-digit operands 70 % of the time instead of 40 %, half of the products are a three-digit number times a digit, and divisions and halves reach larger numbers. 30 % of the word problems use numbers up to 99.
- **Square roots** of 2 to 31 instead of 11 values, in four wordings ("Find the square root of 625.", "441의 제곱근을 구하세요."). 81 stays out: "What is the square root of 81?" is a request-set fact.
- **More wordings.** Word problems also say "finds", "is given", "wins", "picks up" and "receives" (주웠습니다, 얻었습니다, 모았습니다, 선물로 받았습니다), half of them in the first person ("I have 34 coins and find 22 more."), and use bags, jars, baskets, packs and crates (봉지, 바구니, 통, 접시; Korean also "한 통에 … 들어 있습니다. 네 통에는 …"). The request set's own verb and container ("buy", "box"; 샀습니다, 상자) stay out, so its two word problems still test wording that was never trained.

`--hold-out` keeps the old test and validation files of 6.40 and 6.41 out of the new files. It also leaves out any request whose answer has the same numbers in another wording, so the old test is as unseen as before and the new runs are scored on it. Without the new options the tool writes the files of 6.39–6.41 byte for byte.

| training file (8,000 conversations) | arithmetic | word problems | square roots | operands of 3+ digits |
|---|---|---|---|---|
| English, 6.40 | 1,507 | 1,249 | 20 | 1,137 of 5,492 |
| English, wide | 1,873 | 1,509 | 164 | 2,222 of 6,600 |
| Korean, 6.41 | 1,560 | 1,280 | 42 | 1,142 of 5,638 |
| Korean, wide | 1,942 | 1,486 | 168 | 2,264 of 6,688 |

**Runs.** The runs of 6.40 (GPT-2 Dolly SFT) and 6.41 (KoGPT2 SFT) with the wide files in place of the calculator files, mixed with Dolly in the same order. Everything else is unchanged: CUDA build, 1,500 steps, lr 5e-5, block 256, batch 8, the validation loss lowest at the last step. English 875 s at 4,043 tokens/s, Korean 972 s at 3,916 tokens/s. Scoring is that of 6.40 and 6.41, on the same request sets and the same old skill tests.

| | English C (6.40) | English wide | Korean C (6.41) | Korean wide |
|---|---|---|---|---|
| **Request set score**, calculator on | 0.494 | 0.465 | 0.345 | 0.357 |
| arithmetic (of 10) | 9 | **10** | 7 | **8** |
| fact (of 30) | 9 | 9 | 8 | 7 |
| format (correct + partly) | 8 + 1 | 7 + 1 | 5 + 1 | 6 + 1 |
| rewrite (correct + partly) | 10 + 1 | 9 | 3 + 1 | 3 + 1 |
| classify (of 10) | 5 | 4 | 5 | 5 |
| Request set score, calculator off | 0.388 | 0.347 | 0.262 | 0.250 |
| Old skill test, exact match (600) | 90.5 % | 90.3 % | 82.7 % | 80.7 % |
| held-out arithmetic (123) | 113 | 114 | 98 | 95 |
| held-out word problems (89 / 91) | 89 | 89 | 87 | 83 |
| square roots in it (10 / 9) | 8 | **10** | 1 | **7** |
| operand copied wrongly into the call | 7 | 9 | 17 | **30** |
| New skill test (600), calculator on | — | 90.3 % | — | 83.3 % |
| square roots in it | — | 21 of 21 | — | 22 of 22 |
| Dolly test loss (nats per answer token) | 2.714 | 2.711 | 3.758 | 3.756 |

**Observations.**

1. **Square roots were a matter of examples.** With 164 instead of 20 trained square roots in four wordings, English gets all 10 of the old test and 21 of 21 of the new one. Korean goes from 1 of 9 to 7 of 9 and 22 of 22, and the Korean request-set fact "81의 제곱근은 무엇인가요?" is now answered with a call ("<<sqrt(81)=9>>9"). The halving "<<64/2=32>>" is gone except once in Korean.
2. **Other verbs taught the unseen one.** "I have 3 apples and buy 4 more." is now "You have <<3+4=7>>7 apples.", and "세 상자에는 달걀이 몇 개인가요?" is "세 상자에는 달걀이 모두 <<12*3=36>>36개 있습니다.". Neither "buy" nor 상자 was trained; five other verbs and four other containers were. English arithmetic is now 10 of 10. Korean still fails "123 더하기 456" ("<<126+456=") and the apples ("사과 1개는 <<2+4=6>>6개입니다.").
3. **Twice the three-digit operands did not improve copying.** English copies about as badly as before (9 operands against 7). In Korean, operand errors rise from 17 to 30 ("12 나누기 6은 <<126/6=21>>", "266 빼기 87은 <<216-87=129>>"), and the held-out sums fall from 98 to 95. The model restates the numbers correctly in its sentence and then miscopies them a few tokens later into the call. A likely reading is that more varied numbers give the model more near-misses to confuse, not a better copying skill; 6.40 traced the errors to the same weakness as 6.22.
4. **The other categories moved by one or two requests each way.** English loses 3 requests in format, rewrite and classify, and the request-set score falls from 0.494 to 0.465. Korean gains one fact and one format, and the score rises from 0.345 to 0.357. The Dolly losses are unchanged in the third decimal. With 3,400 instead of 2,750 arithmetic and word problems, the other skill families have fewer examples. Their changes are within the run-to-run variation that one seed cannot separate.

Data can teach the model a form (when to call, which function, which wording means which operation); it did not teach it to copy numbers more exactly. What is left of the calculator errors needs a check outside the model, for example comparing the numbers of the call with those of the request before computing.

Reproduce: `python tools/skill_tasks.py wide_en --seed 1 --calculator --arith wide --hold-out calc_test.jsonl calc_val.jsonl` with the files of 6.40, and `python tools/skill_tasks.py wide_ko --lang ko --seed 1 --calculator --arith wide --hold-out skko_calc_test.jsonl skko_calc_val.jsonl` with those of 6.41. Then mix, train and score as in 6.40 and 6.41, scoring on the old test files.

## 6.43 Checking the call against the request

**What changed.** 6.42 found that more data does not make the copying of numbers into a call more exact. The model restates "902 minus 681" correctly and then writes "<<902-651=". Here the program checks the call before computing it. `lm_chat --calculator --check-calls` compares the numbers of `<<expr=` with those of the request (`repair_call_numbers`, `include/nn/data/calculator.h`; flow in chapter 8.37).

- **Supported numbers.** Each number in the request supports one number of the call, and the result of an earlier call supports any number.
- **The repair.** If some call numbers are unsupported and exactly as many request numbers are left unused, each unsupported number is replaced by one of them. The program takes the assignment with the smallest total edit distance among those in which every pair looks like a miscopy: both integers or both decimals, lengths within one digit, at most half of the digits (rounded up) changed.
- **Applying it.** The model's tokens of the call are cut back to "<<", the repaired call is written in their place, and the result is appended as before.

The check leaves alone what the request does not write in digits. "three boxes" and the 2 of a halving ("<<64/2=") leave no request number over, so those calls pass unchanged. It also leaves alone what does not look like a miscopy: two swapped digits of a two-digit number change both digits. The models are those of 6.40–6.42, unchanged. Without `--check-calls` the answers are those of 6.41 byte for byte (checked on the Korean skill test).

| | English C (6.40) | English wide (6.42) | Korean C (6.41) | Korean wide (6.42) |
|---|---|---|---|---|
| Old skill test, exact match, calculator on | 90.5 % | 90.3 % | 82.7 % | 80.7 % |
| … with `--check-calls` | **91.2 %** | **91.0 %** | **84.3 %** | **83.8 %** |
| held-out arithmetic (123): on → check | 113 → 117 | 114 → 118 | 98 → 105 | 95 → 108 |
| held-out word problems (89 / 91): on → check | 89 → 89 | 89 → 89 | 87 → 90 | 83 → 89 |
| calls repaired | 7 | 9 | 16 | 25 |
| … of them now right / still wrong / made wrong | 5 / 2 / 0 | 4 / 5 / 0 | 10 / 6 / 0 | 19 / 6 / 0 |
| Request set score: on → check | 0.494 → 0.494 | 0.465 → 0.465 | 0.345 → **0.369** | 0.357 → **0.381** |
| request-set arithmetic (of 10): on → check | 9 → 9 | 10 → 10 | 7 → **9** | 8 → **10** |

**Observations.**

1. **The check repairs most miscopied operands and harms none.** All 57 repaired calls now use only numbers of the request. No answer that was right before is wrong after the check. With both the wide data of 6.42 and the check, the Korean model answers all 10 arithmetic requests and its request-set score rises from 0.345 to 0.381. "123 더하기 456은 <<126+456=" becomes "<<123+456=579>>". In the apples request, "<<2+4=" becomes "<<3+4=7>>". That answer now passes the check, but it still reads "사과 1개는 7개입니다.": the check repairs only the call, not the sentence around it.
2. **What is left is the model's own sentence.** 19 repaired answers are still wrong. In 17 the sentence restates a wrong number around a now correct call. "474 - 393 = ?" is answered "474 - 383 is <<474-393=81>>81.", and "3의 2제곱을 구하세요." is answered "3제곱은 <<3^2=9>>9입니다.". A loose check, such as one that looks for the result, counts these as right; exact match does not. One repair is a division written in the wrong order, "<<2/2=" for 22 shared among 2. Only one number was unsupported, so the call became "<<2/22=": the check compares the numbers, not their order. One is a square root written without `sqrt` ("<<112=" became "<<121=").
3. **The errors that remain are of other kinds.** After the check, English C has 6 wrong held-out sums: 2 square roots, 2 restated numbers, one result copied wrongly after the call ("<<352+939=1291>>951") and one answer with a space in front. English wide has 5, all restated numbers. Korean wide has 17: 10 restated numbers, one square root and 6 calls the rule does not repair. In those the operator is wrong ("60 - 48은 <<60+48="), a native number word gives no digit to compare ("여섯 봉지"), or a halving's 2 is unsupported too ("266의 절반은 <<216/2="), which leaves two unsupported numbers against one unused.
4. **The check and the data fix different things.** Wider data fixed square roots and wording (6.42), which the check cannot touch. The check fixes copying, which the data did not. Together they give the best Korean results of this series: 83.8 % on the skill test, against 80.7 % for the wide model alone and 82.7 % for C.

A tool's input can be checked against what the user wrote, just as its output is computed rather than generated. The rule is narrow on purpose: it changes a number only when the request has exactly one unused number that the miscopied one resembles.

Reproduce: the `lm_chat` commands of 6.40–6.42 with `--calculator --check-calls`.

---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^nanogpt]: A. Karpathy, *nanoGPT*, https://github.com/karpathy/nanoGPT (README, shakespeare_char section: best validation loss 1.4697 for 6 layers, 6 heads, 384 channels, context 256; about 1.88 for the CPU settings block 64, 4 layers, 4 heads, 128 channels. The README gives no parameter count. Read December 2026; the README now marks the repository as deprecated in favour of nanochat).
[^iris]: R. A. Fisher, "The use of multiple measurements in taxonomic problems," *Annals of Eugenics* 7(2), 179–188, 1936. Data set: Fisher, R. (1936). *Iris* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76 (CC BY 4.0).
[^lecun98]: Y. LeCun, L. Bottou, G. B. Orr and K.-R. Müller, "Efficient BackProp," in *Neural Networks: Tricks of the Trade*, LNCS 1524, Springer, 1998 (input standardization, 1/√fan-in weight scale).
[^shannon]: C. E. Shannon, "Prediction and entropy of printed English," *Bell System Technical Journal* 30(1), 50–64, 1951.
[^elhage]: N. Elhage et al., "A mathematical framework for transformer circuits," *Transformer Circuits Thread*, 2021, https://transformer-circuits.pub/2021/framework/index.html (attention heads as information-moving lookups).
[^kaplan]: J. Kaplan et al., "Scaling laws for neural language models," arXiv:2001.08361, 2020 (training compute ≈ 6 × parameters × tokens).
[^kogpt2]: SK Telecom, *KoGPT2* (skt/kogpt2-base-v2), https://github.com/SKT-AI/KoGPT2, https://huggingface.co/skt/kogpt2-base-v2 (CC BY-NC-SA 4.0; files read December 2026).
[^tinystories]: R. Eldan and Y. Li, "TinyStories: How small can language models be and still speak coherent English?," arXiv:2305.07759, 2023. Data set: roneneldan/TinyStories, https://huggingface.co/datasets/roneneldan/TinyStories, files `TinyStoriesV2-GPT4-train.txt` (2,227,753,162 bytes) and `TinyStoriesV2-GPT4-valid.txt` (22,502,601 bytes), CDLA-Sharing-1.0, downloaded December 2026; not part of this repository.
[^chinchilla]: J. Hoffmann et al., "Training compute-optimal large language models," arXiv:2203.15556, 2022.
[^holtzman]: A. Holtzman, J. Buys, L. Du, M. Forbes and Y. Choi, "The curious case of neural text degeneration," *ICLR*, 2020. arXiv:1904.09751 (nucleus sampling).
[^dolly]: M. Conover et al., *Free Dolly: Introducing the world's first truly open instruction-tuned LLM*, Databricks, 2023. Data set: databricks/databricks-dolly-15k, https://huggingface.co/datasets/databricks/databricks-dolly-15k (CC BY-SA 3.0; file `databricks-dolly-15k.jsonl`, 13,085,339 bytes, read December 2026).
[^dollyko]: nlpai-lab, *databricks-dolly-15k-ko*, https://huggingface.co/datasets/nlpai-lab/databricks-dolly-15k-ko (Korean translation of databricks-dolly-15k by the DeepL API; CC BY-SA 3.0; gated, access after accepting the dataset's conditions; file `databricks-dolly-15k-ko.jsonl`, 15,212,862 bytes, December 2026).
[^popovic]: M. Popović, "chrF: character n-gram F-score for automatic MT evaluation," *Proc. 10th Workshop on Statistical Machine Translation (WMT)*, 2015, pp. 392–395.
[^dpop]: A. Pal, D. Karkhanis, S. Dooley, M. Roberts, S. Naidu and C. White, "Smaug: Fixing failure modes of preference optimisation with DPO-Positive," arXiv:2402.13228, 2024.
[^gsm8k]: K. Cobbe et al., "Training verifiers to solve math word problems," arXiv:2110.14168, 2021 (GSM8K; calculator annotations `<<48/2=24>>` in the solutions, evaluated at sampling time).
