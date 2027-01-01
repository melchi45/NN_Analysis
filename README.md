# NN_Analysis: from a simple MLP to training an LLM (GPT)

[![CI](https://github.com/melchi45/NN_Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/melchi45/NN_Analysis/actions/workflows/ci.yml)
[![Coverity Scan](https://github.com/melchi45/NN_Analysis/actions/workflows/coverity.yml/badge.svg)](https://github.com/melchi45/NN_Analysis/actions/workflows/coverity.yml)

This repository started as a Windows MFC test application that implemented a back-propagation network with node and link objects. This version removes MFC and turns it into a **portable C++17 project built with CMake**. It then extends the same back-propagation principle **in five stages until it trains a character-level GPT language model**. No external libraries are used.

## Abstract

Large language models are trained with the same three ingredients as a textbook multi-layer perceptron: a forward pass, a loss, and back-propagation of its gradient. This project makes that continuity concrete. It starts from an existing C++ back-propagation network in which every neuron and every weight is a separate object. It then evolves that code step by step into a decoder-only transformer (a "mini GPT") that learns to write text one character at a time.

Each step adds exactly one idea:

1. the same equations as matrix operations,
2. the loss and optimizer used for language models,
3. tokens and embeddings,
4. causal self-attention.

Every step is verified before the next one builds on it. The verification uses finite-difference gradient checks of every layer, training regression tests, and results that are bit-identical across compilers and thread counts.

The implementation is dependency-free C++17 and runs on Windows, Linux and macOS. It is meant to be read, so the code favours explicit forward and backward passes over automatic differentiation. Each derivation is written out in the documentation next to the code that implements it.

The measured results show that the original network and its tensor rewrite reach the same accuracy (98% on iris). The character MLP reduces the validation loss from 3.89 (uniform guess) to 1.90. The mini GPT reaches 1.93 on the small bundled text. That last result also illustrates that, without more data, a better architecture alone does not help: overfitting becomes the bottleneck. On the 1.1 MB tiny-shakespeare text the overfitting disappears, and adding a BPE tokenizer, rotary position embeddings and dropout lowers the validation loss from 1.77 to 1.60 nats per character (perplexity 5.0) with the same model size.

```
Stage 1 classic     node/link object MLP (original code, driven from a CLI)    iris 98%
Stage 2 tensor MLP  the same equations as matrix (tensor) operations          iris 98%, same result on MSVC and GCC
Stage 3 CE + AdamW  loss and optimizer needed for LMs + gradient checks       iris 98.7%, cross 99.5%
Stage 4 char MLP LM embeddings + next-character prediction (Bengio 2003)      val loss 1.90 (ln V = 3.89)
Stage 5 mini GPT    self-attention + transformer blocks (GPT-2 architecture)  val loss 1.93, identical on MSVC/GCC
        + options   KV cache, BPE, RoPE, dropout, tying, batched generation   tiny-shakespeare: 1.60 nats/char
```

## Key features

What the library and its programs can do today. [Roadmap / TODO](#roadmap--todo) lists the same work step by step with its measurements.

| Area | Features | Programs | Details |
|---|---|---|---|
| **Classic network** | The original node/link back-propagation network without MFC; momentum, epoch training, learned sigmoid steepness | `classic_train` | [1](docs/01_mlp_backprop.md) |
| **Tensor MLP** | Any layer sizes; sigmoid, tanh, ReLU, GELU; MSE or softmax cross-entropy; SGD with momentum or AdamW | `mlp_train` | [2](docs/02_tensor_mlp.md) |
| **Language models** | Character MLP; mini GPT with causal self-attention, learned or rotary positions, weight tying, dropout | `charlm_train`, `gpt_train` | [3](docs/03_language_model.md), [4](docs/04_transformer_gpt.md) |
| **Tokenizers** | Characters, BPE, GPT-2 style byte-level BPE, chat tokens | `gpt_train --tokenizer` | [3](docs/03_language_model.md) |
| **Training** | Cosine schedule, gradient clipping and accumulation, early stopping, mixed precision (bf16, fp16), runs that stop and resume bit for bit | `gpt_train` (all); `charlm_train`, `mlp_train` (resuming, accumulation) | [3](docs/03_language_model.md), [5](docs/05_usage.md) |
| **Pre-trained models** | Imports GPT-2 small (124 M) and the Korean KoGPT2 from `safetensors` files; fine-tuning | `gpt2_import`, `gpt_train --init-from` | [5](docs/05_usage.md) |
| **Chat** | Instruction tuning (SFT) in English and Korean, preference tuning (DPO), calculator calls while answering | `chat_tasks`, `gpt_train --chat`, `dpo_train`, `lm_chat` | [4](docs/04_transformer_gpt.md), [5](docs/05_usage.md) |
| **Generation** | KV cache; temperature, top-k, top-p, repetition controls; several prompts at once; attention maps | `lm_generate`, `lm_chat` | [4](docs/04_transformer_gpt.md) |
| **Evaluation** | Exact loss, perplexity and bits per character; a fixed set of 100 requests in English and Korean | `lm_eval`, `lm_chat --eval-set` | [5](docs/05_usage.md), [eval](eval/README.md) |
| **Video analysis on request** | An MCP server for camera programs: finds and counts people and vehicles, tells who stays too long or looks alike on another camera; requests in Korean and English | `nn_mcp` | [10](docs/10_video_analyst.md) |
| **Speed** | AVX2 and OpenMP on the CPU; optional CUDA backend (`-DNN_USE_CUDA=ON`) that runs whole GPT training and generation steps on the GPU | `nn_bench` | [5](docs/05_usage.md), [6](docs/06_results.md) |
| **Quality** | Gradient checks of the layers, unit and training regression tests, results that don't depend on the number of threads; CI on Windows, Linux and macOS with a sanitizer build | `ctest` | [7](docs/07_ci.md) |

**Not included:** image layers (convolution, pooling), reading or running ONNX models, and video input. The library works on numbers and text.

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure     # Windows (Visual Studio): add -C Release

./build/bin/classic_train                      # stage 1: train iris with the original network
./build/bin/mlp_train --loss ce --optim adamw --layers 4,16,3 --act relu --batch 16 --lr 0.01 --standardize
./build/bin/charlm_train                       # stage 4: character MLP language model
./build/bin/gpt_train                          # stage 5: train the mini GPT and generate text
./build/bin/lm_generate --ckpt gpt.ckpt --prompt "Attention " --tokens 300
./build/bin/chat_tasks --out tasks             # chat fine-tuning: synthetic instruction tasks
./build/bin/gpt_train --chat tasks_train.jsonl --chat-val tasks_val.jsonl --block 32 --save chat.ckpt
./build/bin/lm_chat --ckpt chat.ckpt --ask "reverse: hello"
./build/bin/nn_bench                           # performance benchmark
```

The project builds on Windows (Visual Studio 2022), Linux (GCC/Clang) and macOS (AppleClang). When OpenMP is available, multiple cores are used automatically.

## Documentation

| Document | Contents |
|---|---|
| [docs/01_mlp_backprop.md](docs/01_mlp_backprop.md) | neuron, MLP, loss, gradient descent, **derivation of back-propagation**, momentum; mapping to the classic code; limits of the classic design and the bugs that were fixed |
| [docs/02_tensor_mlp.md](docs/02_tensor_mlp.md) | tensor design, matrix derivatives of Linear, **why one matrix product equals the neurons of chapter 1** (with an animated figure), Module/Layer, deterministic RNG, **gradient checking**, OpenMP |
| [docs/03_language_model.md](docs/03_language_model.md) | softmax CE derivation, AdamW, schedule and clipping, tokenization, **embeddings**, next-token prediction, character MLP LM, sampling, overfitting, checkpoints |
| [docs/04_transformer_gpt.md](docs/04_transformer_gpt.md) | **self-attention and its backward pass**, causal mask, multiple heads, LayerNorm derivative, residuals, GELU, initialization, parameter count, differences from real LLMs |
| [docs/05_usage.md](docs/05_usage.md) | building on each OS, directory layout, options and examples of every program, data formats |
| [docs/06_results.md](docs/06_results.md) | **measured results**: accuracy, learning curves, generated samples, gradient checks, performance benchmark |
| [docs/07_ci.md](docs/07_ci.md) | GitHub Actions (build matrix, training, benchmark) and **how to set up Coverity Scan** |
| [docs/08_diagrams.md](docs/08_diagrams.md) | **Mermaid diagrams** with explanations: architecture, class structure, model and transformer data flow, training and generation flows, sequence diagrams, call stacks |
| [docs/09_references_ip.md](docs/09_references_ip.md) | **References, patents and IP**: papers behind every method, standards, related software, data-set provenance and licenses, relevant patents, licensing of this repository |
| [docs/10_video_analyst.md](docs/10_video_analyst.md) | **video analysis on request**: an MCP server that understands requests and answers them from the pictures and data of cameras |

Every chapter cites its sources in footnotes at the point where a method is introduced.

**Theory guide.** [NN_Analysis theory guide: from back-propagation to a mini GPT](https://claude.ai/artifact/6kuqpnDAXxmGL9YDNPNzun) is study material built from chapters 1–9 and the source code. It walks through the five stages (back-propagation and momentum; tensors and gradient checking; softmax CE, AdamW and tokens; attention and the mini GPT; compute and bottlenecks). Each chapter has learning goals, intuition, a derivation, a code map and check questions with answers. Interactive graphs, 3D plots and animations go with the key equations, the questions and their answers. Chapter 4 follows the chat models up to the fixed request set, skill instructions and calculator calls in English and Korean (chapters 6.38–6.41), chapter 5 the performance work up to top-k selection on the GPU (chapter 6.37), and the guide ends with a revision history.

## Plan

The work follows five stages. Every stage is a separate commit that builds and passes its tests on its own.

| Stage | Goal | Key deliverables | Exit criterion (automated test) |
|---|---|---|---|
| 1. Portability | Remove MFC; keep the original network working | CMake build, `classic_train` CLI, classic bug fixes | `classic_iris`: ≥ 95% on iris |
| 2. Tensors | Re-express the network as matrix operations | `Tensor`, `Module/Layer`, `Linear`, activations, MSE, SGD+momentum, `mlp_train` | `mlp_iris_classic_settings`: same accuracy with the original hyper-parameters |
| 3. LM training tools | Add what language models need for training | softmax cross-entropy, AdamW, clipping, cosine schedule, double-precision gradient checks | `test_gradcheck`, `mlp_*_ce_adamw` |
| 4. Language model | Learn from text | UTF-8 tokenizer, `Embedding`, `TextDataset`, `CharMLP`, checkpoints, sampling | `charlm_sample_text`: val loss < 2.3 (ln V = 3.89) |
| 5. Transformer | Replace the fixed window with attention | `LayerNorm`, `CausalSelfAttention`, `TransformerBlock`, `MiniGPT`, `nn_bench` | `gpt_sample_text`, causality test, GPT gradient check |
| Cross-cutting | Make it trustworthy and repeatable | docs, GitHub Actions on 4 platforms, training and benchmark jobs, Coverity Scan | CI green on every push |

Design principles:
- **Explicit math over magic.** Every layer has a hand-written `backward()` that matches a derivation in `docs/`, and every one is gradient-checked.
- **One idea per stage.** The diff from one stage to the next is small enough to read.
- **Reproducible everywhere.** Portable RNG, little-endian checkpoints and race-free parallel loops give identical results across compilers, operating systems and thread counts.
- **No dependencies.** C++17 and the standard library only; OpenMP and the CUDA (cuBLAS) backend are optional.

## Roadmap / TODO

[ROADMAP.md](ROADMAP.md) has the current status, the order of the next milestones and how each one is accepted. CUDA steps 2 and 3 are measured (chapters 6.13, 6.14); the assistant work (M6) waits on the choice of a target domain.

Done:
- [x] Remove MFC, build with CMake on Windows, Linux and macOS
- [x] Fix the classic code (`Save` writing uninitialized memory, `Pattern` leak, CRLF loading, virtual destructors)
- [x] Tensor library with explicit forward/backward and gradient checks
- [x] Softmax cross-entropy, AdamW, gradient clipping, cosine learning-rate schedule
- [x] Character tokenizer, embeddings, character MLP language model
- [x] Causal self-attention, transformer blocks, mini GPT, sampling with temperature/top-k/top-p (nucleus; [chapter 6.19](docs/06_results.md))
- [x] Portable checkpoints, early stopping on validation loss
- [x] OpenMP kernels, benchmark program
- [x] GitHub Actions (build matrix, training, benchmark) and Coverity Scan workflow
- [x] Documentation with derivations, measured results and diagrams
- [x] Weight tying between `wte` and `lm_head` (`gpt_train --tie-weights`)
- [x] KV cache for O(T) generation per token (default in `lm_generate`; `--no-kv-cache` to compare). Logits are identical to full recomputation within the context window, and generation is about 24× faster for a 64-token window.
- [x] Resumable training: weights, AdamW state, RNG and progress saved with `--state`, continued with `--resume`. The result is bit-identical to an uninterrupted run (checked by a ctest).
- [x] Gradient accumulation for larger effective batch sizes (`gpt_train --grad-accum N`)
- [x] Training on a larger public-domain corpus: tiny-shakespeare (1.1 MB), results in [chapter 6.9](docs/06_results.md)
- [x] Dropout on embeddings, attention weights and residual branches (`gpt_train --dropout p`, off by default) with a train/eval mode in `Module`. Dropout is covered by patent US 9,406,017 B2 (see [chapter 9.5](docs/09_references_ip.md)).
- [x] Byte-pair encoding (BPE) tokenizer (`--tokenizer bpe --vocab N`) behind a `Tokenizer` interface; checkpoint format v2 (v1 files still load)
- [x] Rotary position embeddings (`gpt_train --rope`) instead of the learned position table
- [x] KV cache slides past the window with RoPE (drops the oldest row instead of rebuilding from the last half)
- [x] `--grad-accum` and `--state` / `--resume` / `--stop-after` for `charlm_train` and `mlp_train` too
- [x] Batched generation with per-sequence KV caches (`generate_batch`, `lm_generate --prompts "a|b|c"`), prompts prefilled in one packed pass ([chapter 6.20](docs/06_results.md))
- [x] Ported the classic adaptive-steepness network (`Steepness.h` / `GenSteepness.h`, `classic_train --algo steepness`): each node learns the gain β of its sigmoid; reaches 95% on iris in 163 epochs vs. 296 for plain epoch BP ([chapter 1.9](docs/01_mlp_backprop.md))
- [x] Attention-map export and visualization (`lm_generate --attention-out a.json`, `tools/plot_attention.py`), example in [chapter 6.10](docs/06_results.md)
- [x] Sanitizer build (`-DNN_SANITIZE=ON`, ASan + UBSan) running every ctest in CI
- [x] CUDA build in CI (`-DNN_USE_CUDA=ON`, CUDA 12.9 on Ubuntu GCC and Windows MSVC): compiles the cuBLAS path and the nvcc kernels and runs ctest without a GPU ([chapter 7.1](docs/07_ci.md))
- [x] Benchmark history: `benchmark.yml` records the `nn_bench` throughput of every push to master with github-action-benchmark on the `gh-pages` branch (shared runner by default; see below for a dedicated runner)
- [x] Chapter 2.2.1: why one matrix product equals the neurons of chapter 1, with a static and an animated SVG figure (`tools/make_neuron_matrix_svg.py`) and the Mermaid flow in [chapter 8.25](docs/08_diagrams.md)
- [x] Chat fine-tuning (SFT), [ROADMAP.md](ROADMAP.md) M6 step 1: chat special tokens, JSON Lines conversations, loss on the answer tokens only (`gpt_train --chat`, `--init-from`), generation that stops at `<|end|>`, `lm_chat` and synthetic instruction tasks (`chat_tasks`); theory in [section 4.19](docs/04_transformer_gpt.md), results in [chapter 6.15](docs/06_results.md)
- [x] `lm_eval`: exact loss, perplexity and bits per character of a checkpoint on a held-out text, with `--val-fraction` for the training split and `--stride` for longer context ([chapter 5.4](docs/05_usage.md), results in [chapter 6.16](docs/06_results.md))
- [x] GPT-2-style byte-level BPE (`--tokenizer bytebpe`): 256 byte ids, GPT-2 pre-splitting with Unicode letter/number classes, incremental training (0.18 s for 8,192 tokens on tiny-shakespeare); 2.1 % lower loss per character than the character BPE at the same vocabulary ([section 3.3](docs/03_language_model.md), [chapter 6.17](docs/06_results.md))
- [x] GPT-2 small (124 M) in the engine (`gpt2_import`): GPT-2's vocabulary and weights load into `MiniGPT`; token ids, loss and greedy text equal Hugging Face transformers; 1.87 bits per character zero-shot on tiny-shakespeare ([section 5.4](docs/05_usage.md), [chapter 6.18](docs/06_results.md))
- [x] Fine-tuning GPT-2 small (`gpt_train --init-from`, `--block` as the training window): 618 tokens/s on the GPU, 1.870 → 1.538 bits per character on tiny-shakespeare after 300 steps ([chapter 6.21](docs/06_results.md))
- [x] Chat fine-tuning (SFT) of GPT-2 small on the synthetic tasks: 79.5 % exact match; letter-level tasks are hard for its tokens ([chapter 6.22](docs/06_results.md))
- [x] SFT of GPT-2 small on human-written instructions (databricks-dolly-15k): answer format learned in one epoch, facts still weak ([chapter 6.23](docs/06_results.md))
- [x] The same SFT in Korean: 1.8× the loss per answer and broken answers; a Korean assistant needs Korean pre-training ([chapter 6.24](docs/06_results.md))
- [x] KoGPT2 import (Korean GPT-2 with its own tokenizer) and the same Korean SFT: fluent Korean answers in 77 minutes ([chapter 6.25](docs/06_results.md))
- [x] Repetition controls in decoding (repetition penalty, no repeated n-gram): no more endless answers on the Korean assistant ([chapter 6.26](docs/06_results.md))
- [x] DPO preference tuning in the engine (`dpo_train`); measured on pairs from the model's own mistakes, which do not beat SFT ([chapter 6.27](docs/06_results.md))
- [x] A 29 M parameter base model trained from scratch on TinyStories (2.2 GB): 4.85 hours on one GPU in bf16, exact held-out loss 1.297 nats/token, coherent simple stories; tokenizer training and encoding of multi-GB text on all threads, `gpt_train --val-text` ([chapter 6.31](docs/06_results.md))
- [x] Fixed request set for the chat models (M6 step 5): the same 100 requests in English and Korean with reference answers and automatic checks (`eval/`, `lm_chat --eval-set`, JSON report with the set's fingerprint); GPT-2 Dolly SFT scores 0.214, KoGPT2 SFT 0.208, GPT-2 in Korean 0.076, no model gets arithmetic right ([chapter 6.38](docs/06_results.md))
- [x] SFT on synthetic skill instructions (`tools/skill_tasks.py`: arithmetic, formats, rewrites, classification) mixed with Dolly: request-set score of GPT-2 0.214 → 0.382, rewrites 1 → 10 of 15, Dolly test loss +0.06; arithmetic stays wrong ([chapter 6.39](docs/06_results.md))
- [x] Calculator calls during generation (`lm_chat --calculator`, `tools/skill_tasks.py --calculator`): the model writes `<<7+5=`, the program appends `12>>`; arithmetic on the request set 0 → 9 of 10, held-out sums 92 %, score 0.382 → 0.494 ([chapter 6.40](docs/06_results.md))
- [x] The same skills and calculator in Korean on KoGPT2 (`tools/skill_tasks.py --lang ko`): request-set score 0.208 → 0.345, arithmetic 0 → 7 of 10, held-out sums 80 %; rewrites transfer little (1 → 3 of 15); calculator results now appended without a space for Metaspace tokenizers ([chapter 6.41](docs/06_results.md))
- [x] Wider calculator data (`tools/skill_tasks.py --arith wide`, `--hold-out`): square roots 8 → 10 of 10 (English) and 1 → 7 of 9 (Korean), unseen wordings ("buy", 상자) now answered, English request-set arithmetic 10 of 10; operand copying not improved (Korean errors 17 → 30), see chapter 6.42

Next (models and training):
- [ ] Larger tiny-shakespeare models and longer runs once the performance items below land (the 2000-step runs in chapter 6.9 are still improving)
- [x] Requests about cameras read by a GPT trained here (409 K parameters, Korean and English): 95.0 % of 101 hand-written requests, keywords 78.2 %; pictures looked at with ONNX Runtime ([chapter 10.5](docs/10_video_analyst.md))
- [ ] Video analysis on request over MCP for wisenet-camera-discovery ([chapter 10](docs/10_video_analyst.md), [ROADMAP.md](ROADMAP.md) M8)
- [ ] ONNX models as tools of the language model (`-DNN_USE_ONNX=ON`): the model picks a tool as it calls the calculator, ONNX Runtime does the work, e.g. counting people in a picture ([ROADMAP.md](ROADMAP.md) M7)

Next (performance):
- [x] Cache-blocked matrix multiplication with an AVX2 micro-kernel: products 6–16× faster, CPU training 3.0–4.4× ([chapter 2.8](docs/02_tensor_mlp.md), [chapter 6.28](docs/06_results.md)); no BLAS backend needed at these sizes
- [x] `/arch:AVX2` for MSVC (`NN_AVX2`, also for GCC), measured against GCC 15.2 ([chapter 6.28](docs/06_results.md))
- [x] Parallelize the remaining single-threaded parts (AdamW, LayerNorm parameter gradients, embedding backward), independent of the thread count ([chapter 2.7](docs/02_tensor_mlp.md))
- [x] Attention as matrix products, reused tensor buffers, AVX2 GELU: CPU training another 1.7–2.9×, MSVC within 1.1× of GCC ([chapter 2.8.1](docs/02_tensor_mlp.md), [chapter 6.29](docs/06_results.md))
- [x] Mixed precision (`--precision bf16|fp16`): 16-bit products with float sums and float master weights, fp16 loss scaling; on the GPU 1.2–1.6× faster training with 11–13 % less memory ([chapter 2.8.2](docs/02_tensor_mlp.md), [chapter 6.30](docs/06_results.md))
- [x] Optional CUDA backend, step 1: large linear-layer products with cuBLAS (`-DNN_USE_CUDA=ON`; tensors still in host memory, [chapter 5.2](docs/05_usage.md))
- [x] CUDA step 2: tensors with a GPU copy; Linear, LayerNorm, GELU, residual adds, gradient clipping and AdamW run on the GPU, so parameters, gradients and optimizer state stay there ([chapter 6.13](docs/06_results.md), diagrams in [chapter 8.21](docs/08_diagrams.md))
- [x] Measure CUDA step 2 against step 1 and the CPU, and check that CPU-only runs did not get slower ([chapter 6.13](docs/06_results.md))
- [x] CUDA step 3: attention, softmax cross-entropy (with the chat loss mask), embeddings and dropout on the GPU, so a GPT training step copies no tensor between host and GPU: 56× the CPU for C384, GPT-2 fine-tuning with 1,024 positions 11× faster than step 2 ([chapter 6.14](docs/06_results.md))
- [x] KV cache on the GPU (`--kv-device auto|cpu|gpu` in `lm_generate` and `lm_chat`): a whole generation step on the GPU, GPT-2 small 163 instead of 69 tokens/s (402 instead of 183 for 8 prompts), same greedy text ([section 4.10](docs/04_transformer_gpt.md), [chapter 6.32](docs/06_results.md))
- [x] Generation steps in fewer launches: fused kernels and a CUDA graph per decoding step, and top-k sampling without slow exponentials. GPT-2 small reaches 224 tokens/s (925 for 8 prompts); the logits are equal bit for bit ([chapter 6.33](docs/06_results.md))
- [x] Generation with 16-bit weights (`--gen-precision bf16|fp16`): GPT-2 small reaches 325 tokens/s for one sequence (fp32: 225); the held-out loss is unchanged to four digits, fp16 keeps the greedy text of fp32 ([chapter 6.34](docs/06_results.md))
- [x] Batch sampling in parallel and greedy decoding in one pass: GPT-2 small with 8 prompts reaches 1,935 tokens/s in bf16 (before: 1,087), with the same tokens ([chapter 6.35](docs/06_results.md))
- [x] Greedy token picked on the GPU and logits copied through pinned memory: GPT-2 small with 8 prompts reaches 2,420 tokens/s in bf16 (before: 1,975), one sequence 372, with the same tokens ([chapter 6.36](docs/06_results.md))
- [x] Top-k candidates selected on the GPU: GPT-2 small with 8 prompts and top-k 40 reaches 2,390 tokens/s in bf16 (before: 1,933), with top-p 0.9 2,386 (before: 1,441), with the same tokens ([chapter 6.37](docs/06_results.md))

Next (tooling and quality):
- [ ] Register the project on Coverity Scan and add the `COVERITY_SCAN_TOKEN` / `COVERITY_SCAN_EMAIL` secrets (repository owner; [chapter 7.2](docs/07_ci.md))
- [ ] Register a dedicated self-hosted benchmark runner and set the `BENCH_RUNNER` repository variable to its label; enable GitHub Pages on `gh-pages` to see the charts (repository owner; [chapter 7.3](docs/07_ci.md))
- [ ] ThreadSanitizer job for the OpenMP kernels (needs an instrumented OpenMP runtime, e.g. LLVM libomp built with TSan)

## Layout

```
classic/include/nn_classic/  stage 1: the original node/link network (header-only)
include/nn/, src/            stages 2–5: tensor library (tensor, layers, data, models, optim, loss)
apps/                        classic_train, mlp_train, charlm_train, gpt_train, dpo_train, gpt2_import, lm_generate, lm_chat, lm_eval, chat_tasks, nn_bench, nn_mcp, request_eval
tests/                       unit tests, gradient checks, training regression tests (ctest)
data/                        iris.dat, twoclass.dat, cross.dat, sample.txt
eval/                        fixed request set for the chat models, in English and Korean (chapter 6.38)
examples/classic_nets/       saved classic networks: iris.net, twoclass.net, cross.net
tools/                       figures in docs/ (plot_attention.py, plot_cpu_vs_cuda.py + run_cpu_vs_cuda.ps1, make_neuron_matrix_svg.py),
                             GPT-2/KoGPT2 references and conversion, Dolly to chat format,
                             skill instructions (skill_tasks.py), answer quality, Unicode tables
docs/                        chapters 1–9 (derivations, usage, results, CI, diagrams, references) and images/
.github/workflows/           ci.yml, benchmark.yml, coverity.yml
```

## Original version

The MFC dialog version is still available in the history before this branch (commit `17946a7`). Screenshot: `ann.png`

![original MFC application](ann.png)

## Key references

The methods are taken from the published literature. The most important sources are:

| Topic | Reference |
|---|---|
| Back-propagation | Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors," *Nature* 323, 1986 |
| Neural language model | Bengio et al., "A neural probabilistic language model," *JMLR* 3, 2003 |
| Adam / AdamW | Kingma and Ba, *ICLR* 2015 (arXiv:1412.6980); Loshchilov and Hutter, *ICLR* 2019 (arXiv:1711.05101) |
| Transformer | Vaswani et al., "Attention is all you need," *NeurIPS* 2017 (arXiv:1706.03762) |
| LayerNorm, residuals, GELU | Ba et al. 2016 (arXiv:1607.06450); He et al., *CVPR* 2016 (arXiv:1512.03385); Hendrycks and Gimpel 2016 (arXiv:1606.08415) |
| GPT | Radford et al., OpenAI reports 2018 and 2019; Brown et al., *NeurIPS* 2020 (arXiv:2005.14165) |
| Iris data | Fisher 1936; UCI Machine Learning Repository, https://doi.org/10.24432/C56C76 (CC BY 4.0) |

The full list is in [docs/09_references_ip.md](docs/09_references_ip.md).

## Intellectual property

- **License**: the code is distributed under the **GNU GPL v3.0** ([LICENSE](LICENSE)). No third-party code is vendored. Data-set sources and licenses are listed in [chapter 9.4](docs/09_references_ip.md).
- **Patents**: self-attention-based networks are covered by **US 10,452,978 B2** (Google LLC, active, anticipated expiration 2038-05-23). This repository implements such a network in stage 5. Dropout, which is implemented but off by default (`--dropout`), is covered by **US 9,406,017 B2** (Google LLC / DNNresearch Inc, active, expires 2034-09-03). Details are in [chapter 9.5](docs/09_references_ip.md).
- This information is a summary of public records and **not legal advice**. No freedom-to-operate analysis has been performed. Seek professional advice before commercial use.

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).
