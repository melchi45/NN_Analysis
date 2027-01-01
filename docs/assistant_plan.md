# Plan: from a mini GPT to an assistant model

How NN_Analysis gets from a model that continues text (stage 5) to a model that answers requests: a prompt says what to do, and the model does it. This file is milestone M6 of [ROADMAP.md](../ROADMAP.md).

Written 2026-12-15. Setup assumed in the estimates: one NVIDIA RTX 2000 Ada (16 GB), the development PC of chapter 6.12.

## Goal and honest scope

A large assistant model is built in three steps:

1. **Pre-training**: next-token prediction on a very large text corpus. The model learns language and facts.
2. **Supervised fine-tuning (SFT)**: training on conversations in a fixed chat format (request → answer). The model learns to answer instead of continuing.
3. **Preference tuning** (RLHF, DPO): training on pairs of a better and a worse answer. The model learns which answers people prefer.

NN_Analysis has step 1 at a very small scale (0.9 M parameters, 1 MB of text) and none of steps 2–3. Production assistants have billions of parameters and are pre-trained on trillions of tokens; that scale is out of reach for one PC by many orders of magnitude. The goal of this plan is therefore:

- **Learning goal**: implement all three steps in the C++ engine, so that each one can be read, tested and measured like the earlier stages.
- **Usable goal**: an assistant for a **narrow set of requests** (one domain, one language, short answers), measured on a fixed test set.

Knowledge that changes or is large (documents, manuals, code bases) is better supplied at answer time (retrieval, phase 6) than trained into a small model.

## What is missing today

| Needed | State | Phase |
|---|---|---|
| Special tokens (`<\|user\|>`, `<\|assistant\|>`, `<\|end\|>`) that BPE never splits or merges | missing | 1 |
| Conversation dataset (JSONL) and chat template | missing; `TextDataset` reads one plain text file | 1 |
| Loss only on answer tokens (prompt tokens masked) | missing; every position contributes to the loss | 1 |
| Stop at `<\|end\|>` during generation | missing; generation runs for `--tokens` tokens | 1 |
| Fine-tuning: load weights from a checkpoint, train on other data | missing; `--resume` only continues the same run | 1 |
| Interactive chat with history | missing | 1 |
| Fast GPU training, longer context | CUDA step 2 merged; step 3 open (M2); `block_size` 64–256 in practice | 3 |
| Byte-level BPE (any UTF-8 text, Korean included; GPT-2 vocabulary) | `bytebpe`: trained on the text or GPT-2's own vocabulary (chapters 6.17, 6.18) | 3, 4 |
| Korean vocabulary of a pre-trained model (KoGPT2's `tokenizer.json`) | `spbpe`: character BPE with `▁`, NFKC (chapters 3.3, 6.25) | 4 |
| Perplexity / exact-match evaluation | `lm_eval` (perplexity, bits per character; chapter 6.16) and `lm_chat --eval` (exact match) | 1 |

## Phases

Each phase is a branch and a PR that builds, passes `ctest`, and updates chapters 5, 6 and 8, as before.

### Phase 1. Chat format and SFT in the engine (can start now)

Independent of the CUDA work; small models train on the CPU.

- Tokenizer: reserved special-token ids in `CharTokenizer` and `BpeTokenizer`, saved in the checkpoint; `encode` recognizes their text forms only when asked to (so user text cannot inject them).
- `ChatDataset`: reads JSONL lines `{"messages":[{"role":"user","content":...},{"role":"assistant","content":...}]}`, renders the template, and returns token ids plus a 0/1 loss mask per position.
- Loss: `cross_entropy` with a per-position weight (mask), normalized by the number of answer tokens. Gradient check in `test_gradcheck`.
- `gpt_train --init-from CKPT --data-format chat`: starts from the weights of a pre-trained checkpoint (same tokenizer), new optimizer state, usually a lower learning rate.
- Generation: `stop_tokens` in the sampling options; `lm_chat`, a REPL that keeps the history and drops the oldest turns when the context is full.
- Test bench: a generator script `tools/make_tasks.py` for synthetic instruction tasks. One model, several tasks, the instruction word selects the task: `reverse`, `sort`, `add`, `upper`, `count` and "copy the second word". Held-out prompts use strings and numbers not seen in training.

Exit: a model of at most 1 M parameters reaches ≥ 95 % exact match on the held-out prompts of every task, and the same model trained without the loss mask is measured next to it (chapter 6.15). This is the smallest case of "the prompt chooses the processing".

### Phase 2. Preference tuning with DPO

- DPO loss (Rafailov et al., 2023): for a prompt with a chosen and a rejected answer, compare the log-probabilities of both answers under the trained model and under a frozen copy (reference model). No reward model and no sampling loop are needed, so it fits the engine as one more loss function.
- Dataset: JSONL `{prompt, chosen, rejected}`. For the synthetic tasks the rejected answer is generated automatically (a wrong digit, a wrong order, an answer that does not stop).
- Gradient check of the DPO loss; chapter 4 gets a section on the derivation.

Exit: on the synthetic tasks, DPO after SFT lowers the rate of a chosen error type (for example, answers that do not stop at `<|end|>`) compared with SFT alone, measured on the held-out set.

**Tried (2026-12-22, chapter 6.27).** Built and gradient-checked. With pairs of the model's own mistakes against the reference, the objective is learned, but the exit is not met. Synthetic tasks: 45.3 % exact match at best against 48.7 % for SFT alone; the pairs differ in one or two characters, and the chosen answer loses probability unless `--sft-weight` is set. Korean loops: unfinished answers 70 → 54, repeated phrases unchanged; the decoding controls of 6.26 do more. Next: pairs of plausible answers ranked by preference, from the target domain.

### Phase 3. A small base model trained from scratch

Needs M2 (activations on the GPU) and preferably mixed precision from M3; byte-level BPE from M4.

- Model: about 20–30 M parameters (for example 8 layers, `n_embd` 512, 8 heads, context 512, RoPE, tied weights).
- Data: a few hundred million tokens of simple text with a licence that allows training (a TinyStories-style corpus for English; for Korean, a licence-checked open corpus). The data language decides the tokenizer.
- Rough budget: training costs about 6·N FLOPs per token. For N = 30 M that is 1.8·10⁸ FLOP/token; at an assumed 2–3 TFLOP/s sustained on the RTX 2000 Ada, 300 M tokens take about 5–8 hours. Chapter 6 replaces this estimate with measured throughput.
- Then phase 1 SFT on a small instruction set (a few thousand conversations in the target domain).

Exit: base model and SFT model with measured validation loss, an evaluation on a fixed set of 100 requests (phase 5), and the cost (hours, tokens) in chapter 6.

**Base model done (2026-12-24, chapter 6.31).** 29.4 M parameters (8 layers, 512 channels, context 256 instead of 512: batch 32 × 256 ran 1.4× faster than 16 × 512), trained in bf16 on TinyStories V2: 246 M tokens in 4.85 hours (2.5 TFLOP/s sustained, inside the 2–3 TFLOP/s assumed above), exact held-out loss 1.297 nats/token. It writes coherent simple English stories. The SFT model and the 100-request evaluation wait on the target domain.

### Phase 4. Import pre-trained GPT-2 weights

Training a model that already knows English costs far more than this PC offers, but GPT-2 small (124 M parameters, MIT licence) has the same architecture as `MiniGPT`: pre-LayerNorm blocks, learned positions, GELU with the tanh approximation, biases, tied output weights.

- **Done (2026-12-16, chapter 6.18).** `gpt2_import` (C++) reads `model.safetensors` and writes an NN_Analysis checkpoint, transposing GPT-2's Conv1D matrices (test in `test_lm`).
- **Done.** GPT-2's `vocab.json` and `merges.txt` load into `ByteBpeTokenizer` (50,257 tokens).
- **Done.** Check against Hugging Face transformers (`tools/gpt2_reference.py`): identical token ids on 338,025 tokens, loss equal to 4 decimals, identical greedy text.
- **Checked (2026-12-16, chapter 6.21).** Full fine-tuning runs: 618 tokens/s on the GPU with windows of 256 (3.6 GB host, 2.8 GB GPU); 300 steps on tiny-shakespeare lower held-out 1.870 → 1.538 bits per character. Windows of 1,024 run at 191 tokens/s until attention moves to the GPU (M2).
- **Tried (2026-12-17, chapter 6.22).** SFT on the synthetic tasks of phase 1: 79.5 % exact match (0.81 M character model: 99.9 %). Letter-level tasks (reverse, sort) stay near 50 % because GPT-2's tokens hide the letters; the answers do not carry over to real words. GPT-2 needs natural-language SFT data.
- **Tried (2026-12-17, chapter 6.23).** SFT on databricks-dolly-15k (English, human-written): the answer format is learned in one epoch, facts stay unreliable at 124 M. Owner decision: English first, then the same records in Korean (machine-translated) as a measurement.
- **Tried (2026-12-22, chapter 6.24).** The same SFT in Korean (DeepL translation of Dolly): about 1.8× the loss per answer, 4.4× the tokens and 7.7× the training time, and the answers loop on one phrase or break characters. SFT does not supply a language GPT-2 barely saw. Owner decision: a base model pre-trained on Korean.
- **Tried (2026-12-22, chapter 6.25).** KoGPT2 (skt/kogpt2-base-v2, GPT-2 small pre-trained on Korean, CC BY-NC-SA 4.0: non-commercial only) imported with its own tokenizer and the same SFT: fluent Korean answers, 164 nats per answer against 247 for GPT-2, 77 minutes against 10.9 hours. Facts stay unreliable at 125 M and long answers repeat. A commercial assistant would need a base model with a permissive licence.
- **Tried (2026-12-22, chapter 6.26).** Repetition controls at decoding time on that model: with `--repetition-penalty 1.2 --no-repeat-ngram 4` no answer of 500 runs to the limit (70 greedy), no token 4-gram repeats, and chrF rises from 14.2 to 15.2. The wrong facts stay; counting the request's tokens in the penalty hurts (chrF 11.7). Next lever: SFT data from the target domain.
- Then SFT (phase 1) and DPO (phase 2) on GPT-2 in the engine, with natural-language data. Memory for full fine-tuning in fp32: weights, gradients and two AdamW moments ≈ 16 bytes × 124 M ≈ 2 GB plus activations, which fits 16 GB.

Exit: an SFT GPT-2 in `lm_chat` answering the domain test set better than the phase 3 model (same scoring), both numbers in chapter 6.

### Phase 5. Evaluation (grows with every phase)

- Synthetic tasks: exact match per task (phase 1).
- `lm_eval`: perplexity and bits per character on held-out text (done; needed from phase 3 on).
- Request set: about 100 fixed requests of the target domain with a reference answer and a rubric (correct / partly / wrong, stops properly, follows the format). Scored by hand, or by a stronger model with the rubric, and the scorer is stated next to the numbers.
- Every result names the checkpoint, data, and command, so it can be rerun.
- **Done (2026-12-30, chapter 6.38).** A first request set independent of the domain: `eval/requests_en.jsonl` and `eval/requests_ko.jsonl`, 100 parallel requests with references and automatic checks (include, exclude, word limit), scored by `lm_chat --eval-set` with a JSON report. The domain requests are added to it once the target domain is chosen.
- **Tried (2026-12-30, chapter 6.39).** Synthetic skill instructions (`tools/skill_tasks.py`) mixed with Dolly: the request-set score of the GPT-2 Dolly model rises from 0.214 to 0.382, mostly rewrites and formats, which transfer to words never trained; arithmetic keeps the trained form with wrong numbers. Without the Dolly data the Dolly test loss rises by 1.04 nats: mix new SFT data with the old.
- **Tried (2026-12-30, chapter 6.40).** A calculator as the first tool: answers write results as calls (`<<7+5=12>>12`), `lm_chat --calculator` computes them during generation. Arithmetic on the request set rises from 0 to 9 of 10 at no cost on Dolly; the errors left are numbers copied wrongly into the call. Other tools (a lookup, a date) can use the same loop.
- **Tried (2026-12-30, chapter 6.41).** The same skills and calculator in Korean on KoGPT2: score 0.208 → 0.345, arithmetic 0 → 7 of 10, but Korean rewrites hardly transfer (1 → 3 of 15) and the Korean Dolly loss rises by 0.13. A tool carries over between languages; skills that need new Korean sentences need more than templates. The calculator loop must encode results so that they continue the text exactly (KoGPT2's tokenizer added a space).
- **Tried (2026-12-31, chapter 6.42).** Wider calculator data (`--arith wide`): square roots and new word-problem wordings are learned from examples (the unseen "buy" and 상자 requests now get calls), but copying numbers into the call does not improve with more varied operands (Korean errors 17 → 30). Data teaches the form; exact copying needs a check outside the model.
- **Tried (2026-12-31, chapter 6.43).** Calls checked against the request (`lm_chat --check-calls`): 57 miscopied operands repaired on four models, none made wrong; Korean arithmetic 10 of 10 on the request set. A tool's input can be checked against the user's words; the sentence around the call is still the model's.

### Phase 6. Retrieval (optional)

For requests about documents the model has not seen: split the documents into passages, find the passages most similar to the request (an embedding model, or BM25 as a start), and put them into the prompt before the answer. The SFT data then includes examples that answer from given passages. This makes a narrow model useful on large or changing material without retraining.

## Reference track outside the engine (optional)

To know what is reachable at all, the same SFT data can be used to fine-tune a small open-weight instruct model (around 0.5–1.5 B parameters) with LoRA in PyTorch on the same GPU. It is not part of the C++ engine and would live in a separate folder or repository; its role is a reference score on the phase 5 request set, so the engine's results have something to be compared with.

## Order and dependencies

| Phase | Depends on | Can start |
|---|---|---|
| 1. Chat format and SFT | nothing | now |
| 2. DPO | 1 | after 1 |
| 4. GPT-2 import | 1; byte-level BPE (M4) | in parallel with M2 |
| 3. Base model from scratch | 1; M2; M3 mixed precision; byte-level BPE | after M2 |
| 5. Evaluation | grows with 1–4 | with 1 |
| 6. Retrieval | 1, 5 | after 4 |

Recommended order: 1 → 2 → 4 → 3 → 6. Phase 4 comes before 3 because a pre-trained model shows the effect of SFT and DPO on real language much sooner than a model trained from scratch on this PC.

## Open decisions (owner)

- **Target domain**: which requests the assistant should answer. This decides the SFT data and the request set.
- **Language**: Korean, English, or both. Korean needs byte-level BPE and Korean training data; GPT-2 (phase 4) was trained almost only on English.
- **Data**: own conversations, written by hand, generated with a stronger model (check its terms of use), or open datasets (check each licence).
- **Reference track**: whether to set it up.

## Sources

- Ouyang et al., 2022, *Training language models to follow instructions with human feedback* (SFT + RLHF).
- Rafailov et al., 2023, *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*.
- Radford et al., 2019, *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Eldan and Li, 2023, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*
- Kaplan et al., 2020, *Scaling Laws for Neural Language Models* (the 6·N FLOPs per token estimate).
- Hu et al., 2021, *LoRA: Low-Rank Adaptation of Large Language Models*.
- Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
