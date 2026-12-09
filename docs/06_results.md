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
- **On a single thread g++ is about 1.8–3× faster than MSVC.** The likely cause is a difference in auto-vectorization: g++ `-O3` vectorizes the 8-accumulator dot product with SIMD, while MSVC `/O2` targets SSE2 by default. Enabling `/arch:AVX2` for MSVC may help (not measured).
- **Scaling to 20 threads gives only about 5×.** The matrices are small (a few hundred dimensions), so each thread gets little work. Memory bandwidth, OpenMP synchronization and the parts that remain single-threaded (LayerNorm parameter gradients, AdamW, embeddings) are the bottlenecks. Larger models scale better.
- For reference, optimized BLAS libraries reach tens to over 100 GFLOP/s per core on modern CPUs. This implementation uses simple loops for readability; cache blocking, BLAS integration and GPUs are the next performance steps.
- The stage-5 training throughput differs from the benchmark because the model sizes differ (C=64 vs. 128). The amount of computation is roughly $6 \times$ parameters $\times$ tokens.[^kaplan]

---

## 6.6 Test results (ctest)

All 12 tests pass with both toolchains.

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
| Total time | about 9 s | a few seconds (excluding the first-run delay of new executables on Windows) |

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

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^iris]: R. A. Fisher, "The use of multiple measurements in taxonomic problems," *Annals of Eugenics* 7(2), 179–188, 1936. Data set: Fisher, R. (1936). *Iris* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76 (CC BY 4.0).
[^lecun98]: Y. LeCun, L. Bottou, G. B. Orr and K.-R. Müller, "Efficient BackProp," in *Neural Networks: Tricks of the Trade*, LNCS 1524, Springer, 1998 (input standardization, 1/√fan-in weight scale).
[^shannon]: C. E. Shannon, "Prediction and entropy of printed English," *Bell System Technical Journal* 30(1), 50–64, 1951.
[^kaplan]: J. Kaplan et al., "Scaling laws for neural language models," arXiv:2001.08361, 2020 (training compute ≈ 6 × parameters × tokens).
[^chinchilla]: J. Hoffmann et al., "Training compute-optimal large language models," arXiv:2203.15556, 2022.
