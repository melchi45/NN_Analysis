# Roadmap

Status and plan of NN_Analysis. The README only names the next goals; this file says where the work stands, what comes next in which order, and how each step is accepted.

Last updated: 2027-01-02. Tests that need a graphics card, a browser on Windows or real cameras: [TEST.md](TEST.md).

## Where it stands

| Area | State | Where |
|---|---|---|
| Stages 1–5 (classic network to mini GPT) | done, CI green on 4 platforms | README (first table), chapters 1–6 |
| Model options (KV cache, BPE, RoPE, dropout, tying, batched generation, resume) | done | chapters 5, 6.9 |
| Tooling (sanitizers, benchmark history, attention maps, steepness port) | done; two owner actions open (see M5) | chapter 7 |
| CUDA step 1: large linear products with cuBLAS | merged (PR #7) | chapters 5.2, 6.11 |
| CPU vs. CUDA learning curves | merged (PR #8) | chapter 6.12 |
| CUDA step 2: tensors with a GPU copy | merged (PR #10); measured in 6.13 (PR #28): CPU builds not slower | chapters 5.2, 6.13, 8.21–8.24 |
| CUDA step 3: every activation of a training step on the GPU | PR #28 (M1 and M2) | chapters 5.2, 6.14, 8.21–8.24 |
| M3, first part: cache-blocked matrix multiplication, AVX2, parallel LayerNorm/embedding/AdamW loops | merged (PR #29, CI fix PR #30): products 6–16×, CPU training 3.0–4.4×, KV-cache generation 2.3× | chapters 2.2, 2.7, 2.8, 5.1, 6.28, 8.28 |
| M3, second part: attention as products, reused tensor buffers, AVX2 GELU | merged (PR #31): CPU training another 1.7–2.9×, MSVC within 1.1× of GCC | chapters 2.8.1, 6.29, 8.29 |
| M3, third part: mixed precision (bf16 / fp16) | merged (PR #32): GPU training 1.2–1.6× faster, 11–13 % less GPU memory, same loss within run-to-run variation | chapters 2.8.2, 5.4, 6.30, 8.30 |
| Chapter 2.2.1: one matrix product = the neurons of chapter 1 | merged (PR #10) | `docs/02_tensor_mlp.md`, `docs/images/neuron_to_matrix*.svg`, chapter 8.25 |
| M6 step 1: chat format and supervised fine-tuning | merged (PRs #12, #13): 99.9 % exact match on unseen synthetic requests | `include/nn/data/chat.h`, sections 4.19, 5.4, 6.15, 8.26 |
| CI: CUDA build without a GPU (Ubuntu GCC, Windows MSVC) | merged (PR #14) | chapter 7.1 ⑤ |
| `lm_eval`: exact held-out loss, perplexity, bits per character | merged (PR #15) | sections 5.4, 6.16 |
| Byte-level BPE (`--tokenizer bytebpe`) | merged (PR #16) | sections 3.3, 6.17 |
| GPT-2 small import (`gpt2_import`, GPT-2 vocabulary) | merged (PR #17) | sections 3.3, 5.4, 6.18 |
| Top-p (nucleus) sampling | merged (PR #18) | sections 3.7, 6.19, 8.9 |
| Batched prefill | merged (PR #19) | sections 4.10, 4.17, 6.20, 8.19 |
| GPT-2 fine-tuning check (`--init-from` with a shorter `--block`) | merged (PR #20) | sections 5.4, 6.21 |
| `lm_eval` memory budget (`--max-memory`) | merged (PR #21) | sections 5.4, 6.21 |
| GPT-2 SFT on the synthetic chat tasks | merged (PR #22) | section 6.22 |
| GPT-2 SFT on human-written instructions (Dolly 15k) | merged (PR #23) | section 6.23 |
| GPT-2 SFT in Korean (Dolly 15k translated) | merged (PR #24) | section 6.24 |
| KoGPT2 import (`spbpe` tokenizer, NFKC) and Korean SFT; UTF-8 command lines on Windows | merged (PR #25) | sections 3.3, 3.9, 5.4, 6.25 |
| Repetition controls (`--repetition-penalty`, `--no-repeat-ngram`) and answer-quality measurement | merged (PR #26) | sections 3.7, 5.4, 6.26, 8.9 |
| DPO (`DpoLoss`, `dpo_train`, pairs from the model's own mistakes) | merged (PR #27) | sections 4.20, 5.4, 6.27, 8.27 |
| M6 step 4: 29 M base model from scratch on TinyStories (`--val-text`, BPE and encoding of multi-GB text on all threads) | merged (PR #33): exact held-out loss 1.297 nats/token after 4.85 h on one GPU; coherent simple stories | sections 3.3, 5.4, 6.31 |
| KV cache on the GPU (`--kv-device`) | merged (PR #34): generation 2.4–2.9× faster than the CPU from 29 M parameters (GPT-2 small 163 tokens/s), same greedy text | sections 4.10, 5.2, 5.4, 6.32, 8.31 |
| Fused kernels and a CUDA graph per decoding step; top-k sampling without slow exponentials | merged (PR #35): GPT-2 small 224 tokens/s (925 for 8 prompts), TinyStories 729; logits equal bit for bit | sections 4.10, 5.4, 6.33, 8.32 |
| 16-bit weights for generation (`--gen-precision bf16\|fp16`) | merged (PR #36): GPT-2 small 325 tokens/s (1.44×), batch of 8 1.1×; held-out loss unchanged to four digits; fp16 keeps the greedy text of fp32 | sections 4.10, 5.4, 6.34, 8.33 |
| Batch sampling in parallel, greedy in one pass | merged (PR #37): GPT-2 small, 8 prompts, 1,935 tokens/s in bf16 (1.78×), 1,551 in fp32; the same tokens | sections 3.7, 4.17, 6.35 |
| Greedy token picked on the GPU, logits through pinned memory | merged (PR #38): GPT-2 small, 8 prompts, 2,420 tokens/s in bf16 (1.23×), one sequence 372; the same tokens | sections 3.7, 4.17, 5.2, 6.36, 8.34 |
| Top-k candidates selected on the GPU | merged (PR #39): GPT-2 small, 8 prompts, top-k 40 2,390 tokens/s in bf16 (1.24×), top-p 0.9 2,386 (1.66×), one sequence 375; the same tokens | sections 3.7, 4.17, 5.2, 6.37, 8.35 |
| M6 step 5: fixed request set (`eval/requests_en.jsonl`, `requests_ko.jsonl`, `lm_chat --eval-set`, `--check-set`) | merged (PR #40): 100 requests per language, 83 with automatic checks; GPT-2 Dolly SFT 0.214, KoGPT2 SFT 0.208, GPT-2 Korean SFT 0.076; checks too generous in about 3 of 83 answers | sections 5.4, 6.38, 8.36 |
| SFT on synthetic skill instructions (`tools/skill_tasks.py`), measured on the request set | merged (PR #41): GPT-2 Dolly SFT + skills mixed with Dolly: score 0.214 → 0.382 (rewrites 1 → 10 of 15), Dolly test loss 2.654 → 2.714; skills alone 0.361 but Dolly loss 3.690; arithmetic 0–2 of 10 | sections 5.4, 6.39 |
| Calculator calls during generation (`lm_chat --calculator`, `include/nn/data/calculator.h`) | merged (PR #44): the same SFT with results written as calls: arithmetic 9 of 10 on the request set (1 with the calculator off), score 0.494, held-out sums 113 of 123, Dolly test loss unchanged (2.714) | sections 5.4, 6.40, 8.37 |
| The same skills and calculator in Korean on KoGPT2 (`tools/skill_tasks.py --lang ko`) | merged (PR #46): KoGPT2 SFT score 0.208 → 0.345 (arithmetic 0 → 7 of 10 with the calculator, held-out sums 98 of 123), rewrites 1 → 3 of 15, Korean Dolly test loss +0.13; fixes the calculator for Metaspace tokenizers (space before the result, the token "=1") | sections 5.4, 6.41, 8.37 |
| Wider calculator data (`tools/skill_tasks.py --arith wide`, `--hold-out`) | this PR: square roots 8 → 10 of 10 (English), 1 → 7 of 9 (Korean); unseen wordings learned from other verbs and containers (English arithmetic 10 of 10, Korean 8); operand copying not better (English 7 → 9, Korean 17 → 30 errors); Dolly losses unchanged | sections 5.5, 6.42 |
| Calculator calls checked against the request (`lm_chat --check-calls`) | this PR: an unsupported number of a call is replaced by the unused request number it resembles; 57 repairs on the four models of 6.40–6.42, none made an answer wrong; Korean wide model: request-set arithmetic 10 of 10, score 0.357 → 0.381, held-out sums 95 → 108; English skill test 90.5 → 91.2 % | sections 5.4, 6.43, 8.37 |
| Tool registry and `tool_run` (M7 step 2) | merged (PR #57): `calc` and `detect` run alone; people counted as the reference program does on 8 of 8 pictures, vehicles on 7 (one car at the confidence limit) | chapter 11 |
| Tool calls while answering (M7 step 3, `lm_chat --detector --image`) | merged (PR #58): the model can only write calls that exist; a small model answers 8 of 8 questions about pictures with the detector's numbers; calculator answers identical before and after | chapters 11.5, 11.6 |
| Who chooses the tool (M7 step 4, `tools/tool_tasks.py`, `tool_eval`, `gpt_train --skip-results`, `models/tools.ckpt`) | merged (PR #60): goal of 95 % / 2 % not reached; rules are the default | chapter 11.7 |
| Questions from other programs (M7 step 5, `nn_mcp --chat`, tool `ask`) | merged (PR #61): one question, one sentence; counts from the detector and results of the calculator are checked before the sentence is passed on | chapter 10.7 |
| ONNX files of trained MLPs (`mlp_train --onnx`, `nn/onnx_export.h`) | merged (PR #64): written without a library; ONNX Runtime gives the same numbers, largest difference 1.0e-7 | chapter 5.4 |
| Theory guide (study material built from chapters 1–9) | published; mirrors the docs | [theory guide](https://claude.ai/artifact/6kuqpnDAXxmGL9YDNPNzun), linked from the README |

**Folded into step 3:** the CPU loops read the host pointer once (`data()`) instead of calling `operator[]` per element, and `dev::enabled()` is called after the cheap checks. 6.13 finds no measurable difference either way.

**Known gaps:**

- CI builds and tests the CUDA configuration on runners without a GPU (chapter 7.1 ⑤), so the GPU path itself (`test_cuda`) is still checked only on a local GPU.
- **Closed (2026-12-28, chapter 6.32).** Generation with the KV cache ran on the CPU only (6.14). The cache now lives in GPU memory with `--kv-device gpu` (`auto` from $2^{23}$ multiply-adds per token). Fused kernels and a CUDA graph per decoding step followed (2026-12-28, chapter 6.33): one launch per token. A step's GPU work was then at the memory bandwidth of the fp32 weights; 16-bit weights for generation (2026-12-29, chapter 6.34, opt-in) read half the bytes: 1.4× for GPT-2 small. Batches gained less (1.1×) until the host's sampling was made parallel (2026-12-29, chapter 6.35): now 1.25×. Greedy decoding then stopped copying the logits at all: the GPU picks the token, and other sampling copies them through pinned memory (2026-12-29, chapter 6.36; GPT-2 batch 1.23×). Top-k sampling then moved its selection to the GPU and copies only the candidates (2026-12-29, chapter 6.37): top-k and top-p run within 3 % of the greedy speed. Pure temperature sampling (`--top-k 0`) still copies all logits (6.37, observation 3).
- `bench.json` in the working tree is a local `nn_bench --json` run; it is not tracked and not compared with anything yet.

## Plan

Milestones in the order they should land. Each one is a branch and a PR that builds and passes `ctest` on its own, as the stages did.

### M1. Finish CUDA step 2 (done, 2026-12-23)

1. Commit the pointer-hoisting change above after `ctest` passes in both `build-cpu` and `build-cuda`.
2. CPU regression check: `nn_bench` (CPU build) on `master` before step 2 (`dd26b9d`) and now. Step 2 must not make CPU-only runs slower beyond noise; if it does, fix it before going on.
3. Measure step 2: `nn_bench --large` with `NN_CUDA=0` and with the GPU, and `tools/run_cpu_vs_cuda.ps1` again. Write **chapter 6.13** (step 1 vs. step 2 vs. CPU, tokens/s and host-device traffic per step).
4. Point the README's step 2 item at 6.13.

Exit: 6.13 exists with numbers from one stated setup; CPU throughput within noise of `dd26b9d`.

Outcome (6.13): the CPU builds of steps 2 and 3 are as fast as `dd26b9d` or slightly faster, within the ±9 % spread between repeats. Step 2 makes a product 3–10× faster than step 1 (no copies) and the C384 training step 15× the CPU. The pointer change of step 1 above ships with step 3.

### M2. CUDA step 3: activations stay on the GPU (done, 2026-12-23)

Attention (scores, causal softmax and their backward pass), softmax cross-entropy, embeddings (lookup and the accumulating backward pass) and dropout as GPU kernels, so a GPT training step copies only the loss and the token ids across the bus.

- Same rule as step 2: each kernel computes the formula of the CPU loop it replaces, with a fixed reduction order (no atomics), so runs are reproducible and `--resume` stays bit-identical.
- Dropout masks must come from the same portable RNG stream as on the CPU, or the CPU/GPU comparison needs a stated tolerance instead of equality.
- Tests: `test_cuda` compares every new kernel with its CPU loop (float and double) and gradient-checks `CausalSelfAttention` and the full `MiniGPT` on the GPU.
- Docs: chapters 5.2, 6.14 (measurement), 8.21–8.23 updated.

Exit: a GPT training step with no host copy of any activation (checked by a test that counts downloads); measured speed-up in 6.14.

Outcome (6.14):

- `test_cuda` counts the tensor copies of a training run: steps 2–5 make none. The GPU softmax cross-entropy honours `kIgnore` (rows masked out by chat training).
- Dropout: the second branch of the rule above. A hash of (seed, element), with the seed drawn from the training `Rng`; compared with the CPU by statistics, reproducible and resumable on the GPU.
- Speed: the C384 training step reaches 56× the CPU (step 2: 15×); GPT-2 fine-tuning reaches 3,537 / 3,433 / 2,168 tokens/s at windows of 256 / 512 / 1,024, 5–11× step 2.
- Generation needed a placement fix (decode rows stay on the host) and is at step 2's speed.

### M3. CPU performance

- **Done (2026-12-23, chapter 6.28).** Cache-blocked matrix multiplication (`src/gemm.cpp`, chapter 2.8): packed panels and a 6 × 16 AVX2 micro-kernel; 83–98 GFLOP/s on one thread (before: 5–20), up to 590 GFLOP/s on 20. Each element is one chain of multiply-adds in a fixed order, so results do not depend on the threads or the batch. No BLAS backend: the kernel is within about 15 % of one core's peak at base clock, so a library would add a dependency for little gain.
- **Done (2026-12-23, chapter 6.28).** AVX2 + FMA for MSVC and GCC (`NN_AVX2`, ON on x86-64), measured against GCC 15.2: the products run at the same speed with both compilers; GCC trains 1.5–1.6× faster because it vectorizes the other loops better.
- **Done (2026-12-23, chapter 2.7).** The serial CPU loops (AdamW, SGD, LayerNorm parameter gradients, embedding backward, gradient norm) run on all threads, with results independent of the thread count.
- **Done (2026-12-23, chapter 6.29).** The loops outside the products: attention runs as blocked products (7× faster), large tensor buffers are reused instead of faulted in again every step (the largest gain: 2× by itself), GELU computes `tanh` with AVX2. CPU training 1.7–2.9× faster than after the first part; with 12 threads GCC trains 1.1× faster than MSVC (was 1.55×).
- **Done (2026-12-24, chapter 6.30).** Mixed precision (`--precision bf16|fp16`, chapter 2.8.2): linear layers multiply 16-bit inputs and weights with float sums and keep the 16-bit input for backward; weights, gradients and AdamW stay float; fp16 uses dynamic loss scaling. On the GPU (tensor cores via `cublasGemmEx`) training is 1.2–1.6× faster with 11–13 % less memory; on the CPU, which has no 16-bit arithmetic, it saves memory but not time. M3 is complete.

### M4. Models and training

Larger runs depend on M1–M3; the rest can start any time.

- **Done (2026-12-15).** `lm_eval`: exact loss, perplexity and bits per character of a checkpoint on a held-out file (chapter 5.4); the training estimate differs from it by up to 0.06 nats (chapter 6.16)
- **Done (2026-12-16).** Nucleus (top-p) sampling: `--top-p` in `lm_generate`, `lm_chat` and `gpt_train` (section 3.7, chapter 6.19)
- **Done (2026-12-16).** Batched prefill: the prompts of a batch go through the model in one packed pass, and the head runs only on the last prompt row; bit-identical logits, 1.9× faster prefill (sections 4.17, 6.20)
- **Done (2026-12-15).** GPT-2-style byte-level BPE with pre-splitting and incremental training (`--tokenizer bytebpe`, section 3.3, chapter 6.17). GPT-2's own `vocab.json` / `merges.txt` load since the GPT-2 import (M6 step 3, chapter 6.18).
- Larger tiny-shakespeare models and longer runs (the 2000-step runs in 6.9 are still improving)

### M5. Tooling and quality

- **Done (2026-12-15).** CI job `cuda-build`: builds `-DNN_USE_CUDA=ON` with CUDA 12.9 on Ubuntu (GCC) and Windows (MSVC) and runs `ctest` without a GPU (`test_cuda` skipped, everything else on the CPU path; chapter 7.1 ⑤)
- **Done (2027-01-02).** CI job `threads`: ThreadSanitizer with Archer, which tells it how OpenMP threads wait for each other; `test_threads` runs all 31 parallel loops of the CPU code on large data. No data race found (chapter 7.1)
- Owner actions: Coverity Scan secrets (chapter 7.2); a dedicated benchmark runner (`BENCH_RUNNER`) and GitHub Pages on `gh-pages` (chapter 7.3)

### M6. Assistant model (chat format, SFT, DPO)

From a model that continues text to one that answers requests. Full plan, estimates and open decisions: [docs/assistant_plan.md](docs/assistant_plan.md).

1. **Done (2026-12-15).** Chat format and supervised fine-tuning in the engine: special tokens (`ChatTokenizer`), JSON Lines conversations, `ChatDataset` with a loss mask (`SoftmaxCrossEntropy::kIgnore`), `gpt_train --chat` / `--init-from`, stop tokens in `generate` / `generate_batch`, `lm_chat`, and the synthetic task generator `chat_tasks`. Exit met: a 0.81 M parameter GPT answers 1,199 of 1,200 unseen test requests exactly, every task ≥ 99.5 % (chapter 6.15). Training on every token (`--loss-on all`) learns the answers 2–3× slower at the start but ends at the same accuracy on these tasks (99.75 %).
2. Preference tuning with DPO. **Implemented (2026-12-22, chapter 6.27):** `DpoLoss` (gradient-checked), `dpo_train`, `lm_chat --pairs-out`. The objective is learned (79–98 % of unseen pairs ordered correctly), but with pairs made from the model's own mistakes it does not lower the chosen errors. On the synthetic tasks every DPO run ends below SFT alone (best 45.3 % against 48.7 %; SFT continued: 53.5 %). On the Korean assistant, unfinished answers fall from 70 to 54, but repeated phrases stay and move. The exit is not met with these pairs. DPO needs pairs of plausible answers ranked by preference, which come with the domain data of step 3.
3. Import GPT-2 small (124 M) weights; SFT and DPO on it. Needs byte-level BPE (M4). **Import done (2026-12-16):** `gpt2_import`, token ids, loss and greedy text equal Hugging Face transformers (chapter 6.18). **Fine-tuning checked (2026-12-16, chapter 6.21):** 618 tokens/s on the GPU with windows of 256, 3.6 GB host + 2.8 GB GPU; 300 steps on tiny-shakespeare give 1.538 bits per character (zero-shot 1.870). Windows of 1,024 ran at 191 tokens/s because attention and the softmax still ran on the CPU; with M2 done they run at 2,168 tokens/s (chapter 6.14). **SFT on the synthetic tasks (2026-12-17, chapter 6.22):** 79.5 % exact match after 2,000 steps against 99.9 % for the 0.81 M character model; reverse and sort stay near 50 % because GPT-2's tokens hide the letters. **SFT on human-written instructions (2026-12-17, chapter 6.23):** on databricks-dolly-15k the model learns the answer format in one epoch (test loss 2.654 nats per answer token), but its facts are often wrong. **The same SFT in Korean (2026-12-22, chapter 6.24):** about 1.8× the loss per answer, 4.4× the tokens and 7.7× the training time; the answers loop or break characters. A Korean assistant needs a model pre-trained on Korean. **KoGPT2 (2026-12-22, chapter 6.25):** imported with its own tokenizer (ids and loss equal transformers); the same SFT gives fluent Korean answers in 77 minutes, 164 nats per answer against GPT-2's 247, facts still often wrong. **Repetition controls (2026-12-22, chapter 6.26):** a repetition penalty of 1.2 with no repeated 4-gram removes every unfinished answer (70 of 500 before) and raises chrF from 14.2 to 15.2; the facts do not change. Next: SFT data from the target domain, then DPO.
4. A 20–30 M parameter base model trained from scratch. Needs M2 and mixed precision (M3), both done. **Done (2026-12-24, chapter 6.31):** 29.4 M parameters (8 layers, 512 channels, context 256, RoPE, tied weights, byte-level BPE 8,192) trained in bf16 on TinyStories V2 (2.2 GB, CDLA-Sharing-1.0, not bundled): 246 M tokens in 4.85 hours at 14,846 tokens/s, exact held-out loss 1.297 nats/token (0.46 bits per character). The model writes coherent simple stories; the loss was still falling at the end. To get there, the byte-level BPE trains and encodes in segments on all threads (7 s and 14 s for 2.2 GB, section 3.3), files over 2 GiB load, and `gpt_train --val-text` holds out a separate file. Next: SFT of this model on a small instruction set once the target domain is chosen.
5. Evaluation on a fixed request set, growing with each step; retrieval as an option. **First set done (2026-12-30, chapter 6.38):** the same 100 requests in English and Korean (30 facts, 10 arithmetic, 20 format, 15 rewrite, 10 classify, 15 open), written for this repository, with reference answers and automatic checks (`lm_chat --eval-set`, JSON report with the set's fingerprint, `--check-set` in ctest). On it, GPT-2 Dolly SFT scores 0.214, KoGPT2 SFT 0.208 and GPT-2 after Korean SFT 0.076; no model solves an arithmetic request. Read against the answers, the checks are too generous in about 3 of 83 and never too strict. **First use (2026-12-30, chapter 6.39):** SFT on synthetic skill instructions mixed with Dolly raises the score of the GPT-2 Dolly model from 0.214 to 0.382 (rewrites 1 → 10 of 15) for 0.06 nats on the Dolly test; arithmetic is imitated in form but not learned. **Calculator (2026-12-30, chapter 6.40):** with results written as calls `<<7+5=12>>12` and computed by `lm_chat --calculator`, the same SFT gets 9 of 10 arithmetic requests and a score of 0.494. **In Korean (2026-12-30, chapter 6.41):** the same recipe on KoGPT2 raises its score from 0.208 to 0.345 (arithmetic 7 of 10); rewrites, which change Korean verb endings, transfer little. **Wider calculator data (2026-12-31, chapter 6.42):** more square roots and word-problem wordings fix square roots (Korean 1 → 7 of 9) and teach the unseen wordings of the set, but twice the three-digit operands do not make the copying of numbers into calls more exact. **Calls checked against the request (2026-12-31, chapter 6.43):** `lm_chat --check-calls` replaces a miscopied number of a call by the unused request number it resembles; with it the Korean model answers all 10 arithmetic requests (score 0.381) and no answer is made wrong. What is left is the model restating numbers wrongly in its own sentence. Next: domain requests of step 3 added to the set once the domain is chosen, and a stronger model as a second judge of the open answers.

Owner decisions before step 3: target domain, language (Korean / English), data sources and their licences.

### M7. ONNX models as tools of the language model (started 2027-01-01)

Asked for by the owner: a request to the language model ("how many people are in this picture?") runs an ONNX model and answers with its result. It is the calculator of chapter 6.40 with another program behind it: the model writes the call, the program runs it and appends the result, the model goes on writing.

```
request + picture  ->  choice of the tool  ->  tool registry  ->  ONNX Runtime (CPU or CUDA)
                                                                      |
answer             <-  language model      <-  result as short text  <-
```

What the measurements so far say about it:

- **The pattern works.** With calls, GPT-2 small solves 9 of 10 arithmetic requests instead of 0 (6.40), KoGPT2 7 of 10 in Korean (6.41).
- **Copying is the weak point.** Small models copy operands wrongly, and more calculator data did not help (6.42). So the model never writes a file name, a number of pixels or a path. Inputs get short names from the program (`@1`), and the model only picks a tool and a name.
- **These models see no pictures and follow few free requests** (request-set score at most 0.494). The language model chooses the tool and words the answer; the ONNX model does the seeing.

Steps, each a PR of its own:

1. **ONNX module. Done for one kind of model with M8 step 3:** `Detector` (chapter 10.6) runs YOLOX files. A general `OnnxModel` waits for a second kind. The plan was: `OnnxModel` in a library of its own (`nn_onnx`) behind `-DNN_USE_ONNX=ON`, off by default, so the normal build stays without dependencies. Loads a file, lists inputs and outputs, runs on `Tensor`s; inference only, hence no `Layer` (there is no `backward()`). Exit: a tiny ONNX file made by a script gives the reference values in `ctest`; builds without the option are unchanged.
2. **Tool registry and a program without a language model. Done (2027-01-01, chapter 11).** People are counted like the reference on all 8 test pictures. The plan was: A tool has a name, the types of its inputs and a function that returns short text. `tool_run --tool detect --image a.jpg` with a detection model whose licence allows it (YOLOX, Apache 2.0) and decoding of JPEG. The registry lists what may run; nothing outside it does. Exit: counts of people on test pictures equal those of a reference program.
3. **Generic calls. Done (2027-01-01, chapter 11.6)**, except that the models of 6.40 and 6.41 were not run again: their checkpoints are not in the repository. The calculator was compared on a small model instead. To do by the owner: `lm_chat --calculator` on both checkpoints before and after. The plan was: The calculator becomes the first tool: `<<7+5=12>>` stays as it is, others are written `<<detect(@1)=3 persons, 1 car>>`. While a call is being written, sampling is limited to names of the registry and to inputs that exist, so a call is always valid. Exit: the calculator results of 6.40 and 6.41 are unchanged.
4. **Training data and measurement. Done (2027-01-01, chapter 11.7); the exit was not met.** On 180 hand-written requests the model picks the right tool as often as the rules (75.6 %) and calls more often without need (10.0 % against 6.7 %), so the rules choose and the model only words the answer. A sentence that contradicts the tool is not shown. Next: the same data on GPT-2 and KoGPT2, with one command on the computer with the graphics card (`tools/train_tools.py`, chapter 11.8; tested with tiny models, not yet run with the real ones). The plan was: `tools/skill_tasks.py --tools` writes requests in English and Korean for which a tool is needed, and as many for which none is. Exit: on requests with unseen wordings, the right tool in at least 95 %, a call without need in at most 2 %. **Compared with a plain keyword rule**; if the rule is as good, it is the default and the language model only words the answer.
5. **Use from other programs. Done in another way (2027-01-01, chapter 10.7):** the tool `ask` of `nn_mcp`, as the camera extension and other MCP clients are connected to that already. The camera extension uses it for what `analyze` does not understand (merged there, in its next release; needs `nn_mcp` v0.1.1, released 2027-01-01). The plan was: `lm_chat --serve`: JSON over stdin and stdout, or native messaging for the camera extension ([wisenet-camera-discovery](https://github.com/melchi45/wisenet-camera-discovery), its roadmap item F64).

Rules: the number comes from the tool, never from the model's text, and the answer shows the tool's result beside the sentence. Model files are not bundled.

How the language model and ONNX are connected, and the ways that were not chosen: chapter 11.6.

Owner decisions: the first tools (detection of people and vehicles is proposed); whether ONNX Runtime may be a dependency behind the option; the version, as its GPU packages up to 1.26 need CUDA 12 and newer ones CUDA 13, while this project is measured with CUDA 12.9.

**Export to ONNX** of an MLP trained here, related and independent of it: **done (2027-01-02, chapter 5.4).** `mlp_train --onnx` writes a file that ONNX Runtime runs without this library, with the standardization of the inputs and the softmax in it. ONNX Runtime 1.26 gives the same numbers (largest difference 1.0e-7). Not for the language models.

### M8. Video analysis on request, over MCP (done, 2027-01-02)

Asked for by the owner: requests such as "tell me which cameras show people", "does somebody loiter for more than 5 minutes" or "is the person of camera A on another camera" come from the prompt panel of [wisenet-camera-discovery](https://github.com/melchi45/wisenet-camera-discovery) (its roadmap items F65 and F66) with pictures and JSON of several cameras, are understood by a language model of this project, answered with the help of ONNX, and shown there. Design: [docs/10_video_analyst.md](docs/10_video_analyst.md).

| Step | What | Exit |
|---|---|---|
| 1 ✅ | `nn_mcp`, an MCP server over stdio: `analyze`, `stop`, `status`; find, count, loiter and same on objects sent as JSON; requests understood by keywords | `ctest` talks to the program; every kind on made-up cameras |
| 2 ✅ | The language model chooses: synthetic requests in Korean and English, a GPT small enough to train on a CPU, measured against the keywords of step 1 on wordings neither has seen | the better one is the default; numbers in chapter 10: model 95.0 %, keywords 78.2 % |
| 3 ✅ | ONNX module (M7 step 1) and detection of people and vehicles in pictures without objects, on the CPU or with CUDA | the same people as a reference program on test pictures: 27 of 27 and 6 of 6. CUDA not run yet |
| 4 ✅ | Together with the extension | its tests run the real `nn_mcp`: the published v0.1.1 in its CI, on Linux and Windows. Not tried with real cameras |

M8 is M7 with a fixed set of tools; M7 is complete, with the goal of its step 4 not reached. Since 2027-01-01 `nn_mcp` reads the request before it looks at pictures, and looks only at those it needs (chapter 11.6): 96 and 136 ms instead of about 450 ms with 8 cameras.

### Ongoing: documentation

- Every feature PR updates its chapters (usage 5, results 6, diagrams 8) in the same PR, as before.
- Figures drawn by scripts are regenerated, not edited by hand: `tools/make_neuron_matrix_svg.py`, `tools/plot_cpu_vs_cuda.py`, `tools/plot_attention.py`.
- The theory guide mirrors chapters 1–9: when a chapter changes in a way a reader of the guide would need, update the guide too.
