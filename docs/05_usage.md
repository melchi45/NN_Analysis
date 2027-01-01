# 5. Building and using the programs

## 5.1 Requirements

| Item | Version |
|---|---|
| CMake | 3.16 or newer |
| C++ compiler | C++17 (MSVC 2019+, GCC 8+, Clang 7+, AppleClang) |
| OpenMP | optional (used automatically when available) |
| CUDA Toolkit | optional, 11 or newer with cuBLAS, only for `-DNN_USE_CUDA=ON` (section 5.2) |
| External libraries | none (cuBLAS only with the optional CUDA backend) |

## 5.2 Building

### Linux / macOS
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Windows (Visual Studio 2022)
```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

All executables are placed in `build/bin/`.

### CMake options

| Option | Default | Description |
|---|---|---|
| `NN_USE_OPENMP` | ON (OFF on Cygwin) | OpenMP parallelization |
| `NN_AVX2` | ON on x86-64 | compile for AVX2 + FMA: the CPU matrix multiplication uses its 6 × 16 AVX2 micro-kernel (chapter 2.8). CPUs older than Haswell (2013) stop with an illegal instruction; build them with `-DNN_AVX2=OFF` |
| `NN_BUILD_TESTS` | ON | build the tests and the `nn_f64` (double) library |
| `NN_SANITIZE` | OFF | GCC/Clang only: build everything with AddressSanitizer + UndefinedBehaviorSanitizer (use with `-DNN_USE_OPENMP=OFF`, see chapter 7.1) |
| `NN_SANITIZE_THREAD` | OFF | Clang only: search for data races between the OpenMP threads with ThreadSanitizer (chapter 7.1) |
| `NN_USE_CUDA` | OFF | run large linear-layer matrix products on an NVIDIA GPU with cuBLAS (see below) |
| `CMAKE_BUILD_TYPE` | Release | for single-configuration generators (Make/Ninja) |

AppleClang on macOS has no OpenMP by default. After `brew install libomp` CMake may find it; otherwise the project is built single-threaded.

### CUDA backend (optional)

```powershell
cmake -S . -B build-cuda -DNN_USE_CUDA=ON
cmake --build build-cuda --config Release --parallel
ctest --test-dir build-cuda -C Release --output-on-failure
```

CMake finds the CUDA Toolkit through the `CUDA_PATH` environment variable (set by the Windows installer) or `-DCUDAToolkit_ROOT=...`, and needs `nvcc` for the kernels in `src/cuda_kernels.cu` (`enable_language(CUDA)`). With Visual Studio, the CUDA installer adds the build integration that this needs. The GPU architecture defaults to the GPU of the build machine (`CMAKE_CUDA_ARCHITECTURES=native`). Pass for example `-DCMAKE_CUDA_ARCHITECTURES=89` to build for another GPU. Builds without `-DNN_USE_CUDA=ON` need none of this and are unchanged.

What runs on the GPU (steps 1–3 of the GPU backend; diagrams in chapters 8.21–8.24):

- **Tensors keep a GPU copy** (step 2). A tensor holds its values in host memory, in GPU memory or in both, and copies them only when the other side needs them. CPU code sees current values through `data()` as before. GPU memory is reused through a caching allocator.
- **On the GPU:**
  - `Linear` and the GPT output head (cuBLAS, including the bias and the bias gradient)
  - `LayerNorm`, `GELU` and the residual additions
  - `zero_grad`, `clip_grad_norm` and `AdamW::step`
  - (step 3) causal self-attention: RoPE, the scores, the causal softmax, attention dropout, the weighted sum and the backward pass of all of them
  - (step 3) `Embedding` lookup and its accumulating backward pass, `SoftmaxCrossEntropy`, `Dropout`

  Parameters, gradients, AdamW moments and every activation of a GPT training step stay on the GPU. Per step only the token ids and targets go up and the per-row losses come down; `test_cuda` counts the tensor copies of a training step and expects none.
- **Generation with the KV cache** runs on the GPU when the cache is there (`--kv-device gpu`, and `auto` for models from $2^{23}$ multiply-adds per token: section 4.10, chapter 6.32). With the cache on the host, a step runs on the CPU, except products large enough for the GPU, such as the output head of a large vocabulary.
- **Still on the CPU:** generation with the cache on the host (`forward_cached`), `SGD`, the classic network and `MSELoss`. Their inputs are copied from the GPU when they are read. After training on the GPU, a decoding step below the GPU threshold reads the embedding tables once on the host, so its rows stay there instead of crossing the bus in every layer (chapter 6.14).
- **Dropout on the GPU** draws one 64-bit seed per mask from the training generator and keeps element *i* when a hash of (seed, *i*) is below 1 − p. The masks have the same distribution as the CPU masks but are not the same masks, so a run with dropout is not comparable element by element between CPU and GPU. It is reproducible and resumable on the GPU, because the seed comes from the saved generator. Without dropout CPU and GPU runs agree to rounding.
- **Attention length limit on the GPU:** one row of attention weights lives in shared memory, so the GPU path takes `T` up to 6,016 (float) / 3,008 (double); longer sequences use the CPU loops.
- **Placement follows the data.** An operation runs on the GPU when its input already lives only there, or when it is large enough. For a linear layer the bound is `N*I*O >= 2^22` (measured in chapter 6.11). For the element-wise and per-row operations it is 65,536 elements. Small models therefore stay on the CPU paths.
- Results agree with the CPU loops to rounding but are not bit-identical to them. Runs on the same GPU are reproducible (no atomics, fixed reduction order), so `--state` / `--resume` stays bit-identical. `test_cuda` and `test_cuda_f64` compare both paths; they report "skipped" when no GPU is usable.

| Environment variable | Effect |
|---|---|
| `NN_CUDA=0` | keep everything on the CPU (compare speeds without rebuilding) |
| `NN_CUDA_MIN_WORK=n` | smallest `N*I*O` sent to the GPU (default 4194304 = 2^22) |

The programs run on the CPU when no GPU is found. A CUDA error on the GPU path stops the program with an exception that names the failing call: values that live only on the GPU have no host copy to fall back to. `nn_bench` prints the backend in use.

## 5.3 Directory layout

```
CMakeLists.txt
classic/include/nn_classic/   stage 1: the original node/link network (header-only, kept for learning)
include/nn/                   stage 2+: headers of the tensor library
  tensor.h random.h ops.h module.h loss.h optim.h serialize.h onnx_export.h args.h
  layers/   linear activations sequential embedding layernorm attention transformer_block
  data/     pattern_dataset tokenizer bpe_tokenizer byte_bpe text_dataset json chat
  models/   mlp char_mlp minigpt language_model evaluate gpt2_import
  analyst/  request request_model analyst picture detector (chapter 10)
src/                          library implementation (optional CUDA backend: ops_cuda.cpp, device_ops.cpp, cuda_kernels.cu)
apps/                         executables (table below)
models/                       requests.ckpt, the model that reads requests about cameras (chapter 10)
tests/                        unit tests, gradient checks, training regression tests (ctest)
data/                         iris.dat, twoclass.dat, cross.dat, sample.txt
external/gpt2/                GPT-2's downloaded files for gpt2_import (not in the repository)
examples/classic_nets/        .net files saved by the original application
docs/                         this documentation
.github/workflows/            CI, Coverity
```

## 5.4 Programs

Every program prints its options with `--help`. They assume they are run from the repository root (the default data paths are `data/...`).

| Program | Stage | Purpose |
|---|---|---|
| `classic_train` | 1 | train a pattern file with the original node/link BP network |
| `mlp_train` | 2·3 | tensor MLP: MSE/SGD (original settings) or CE/AdamW; writes ONNX files |
| `charlm_train` | 4 | train the character MLP language model and print a sample |
| `gpt_train` | 5 | train the mini GPT and print a sample |
| `lm_generate` | 4·5 | generate text from a saved checkpoint (char_mlp/gpt) |
| `lm_eval` | 4·5 | exact loss, perplexity and bits per character of a checkpoint on a text |
| `gpt2_import` | M6 | convert OpenAI's GPT-2 weights and vocabulary into a GPT checkpoint |
| `chat_tasks` | M6 | write synthetic instruction tasks as JSON Lines conversations |
| `lm_chat` | M6 | chat with a fine-tuned checkpoint, or score it by exact match or on the fixed request set |
| `dpo_train` | M6 | preference tuning (DPO) of a chat checkpoint on chosen/rejected answer pairs |
| `nn_mcp` | M8 | MCP server for video analysis on request ([chapter 10](10_video_analyst.md)) |
| `tool_run` | M7 | runs one tool of the registry, e.g. counts people in a picture ([chapter 11](11_tools.md)) |
| `tool_eval` | M7 | does a model call the right tool, compared with rules ([chapter 11.7](11_tools.md)) |
| `request_eval` | M8 | how many requests about cameras are read right, by keywords and by the model |
| `nn_bench` | 5 | measure matrix-product GFLOP/s, GPT training speed, generation and prefill throughput, write JSON |

### classic_train
```bash
./build/bin/classic_train --data data/iris.dat --layers 4,5,3 --lr 0.45 --momentum 0.9 \
    --tolerance 0.5 --algo epoch --target-acc 0.95 --seed 1
./build/bin/classic_train --data data/cross.dat --layers 2,10,2 --max-epochs 20000
```
- `--algo epoch`: `Epoch_BP_Link` (the default of the original application); `--algo online`: `BP_Link`; `--algo steepness`: every node also learns the gain β of its sigmoid, starting from `--beta` (default 1.0, section 1.9)
- Output: `--save` (best network, in the original `.net` format) and `--log` (CSV: epoch,error,good)
- The oscilloscope plot of the original MFC window is replaced by the CSV log.

### mlp_train
```bash
# original settings: sigmoid + MSE + full-batch SGD (lr 0.45, momentum 0.9)
./build/bin/mlp_train --data data/iris.dat --layers 4,5,3 --epochs 300

# modern settings: ReLU + softmax CE + AdamW + mini-batches + standardized inputs
./build/bin/mlp_train --layers 4,16,3 --act relu --loss ce --optim adamw --lr 0.01 \
    --batch 16 --epochs 200 --standardize

# a non-linearly separable problem (X-shaped data)
./build/bin/mlp_train --data data/cross.dat --layers 2,16,16,2 --act tanh --loss ce \
    --optim adamw --lr 0.01 --batch 20 --epochs 400 --standardize
```

| Option | Default | Description |
|---|---|---|
| `--layers` | 4,5,3 | layer sizes from input to output; the last one is the number of classes |
| `--act` | sigmoid | hidden activation: sigmoid, tanh, relu, gelu |
| `--loss` | mse | mse (sigmoid outputs) / ce (softmax) |
| `--optim` | sgd | sgd / adamw |
| `--lr` | 0.45 (sgd) / 0.01 (adamw) | learning rate |
| `--batch` | 0 | 0 means the full batch |
| `--standardize` | off | z-score the inputs |
| `--target-acc` | 0 | exit code 1 if the final accuracy is below this value (for CI) |
| `--grad-accum` | 1 | mini-batches per optimizer step (their gradients are averaged) |
| `--state` / `--resume` / `--stop-after` | | save the training state after every epoch / continue / stop after N epochs (bit-identical) |
| `--onnx` | | write the trained network as an ONNX file, see below |

#### Using the trained network in another program (ONNX)

ONNX is a common file format for trained networks: a list of calculation steps with their weights. Programs in Python, C#, Java, JavaScript or C++ run such a file with [ONNX Runtime](https://onnxruntime.ai/) and need nothing of this repository.

```bash
./build/bin/mlp_train --layers 4,16,3 --act relu --loss ce --optim adamw --lr 0.01 \
    --batch 16 --epochs 200 --standardize --onnx iris.onnx
```

```python
import numpy, onnxruntime                      # pip install onnxruntime
session = onnxruntime.InferenceSession("iris.onnx")
flowers = numpy.array([[5.1, 3.5, 1.4, 0.2], [6.0, 2.7, 5.1, 1.6]], dtype=numpy.float32)
print(session.run(None, {"input": flowers})[0].round(3))   # a row per flower, a probability per kind
# [[1.   0.   0.  ]
#  [0.   0.15 0.85]]
```

- **The file takes the numbers of the data file as they are.** With `--standardize` the network has learned from shifted and scaled numbers, so the same shift and scale are the first two steps of the file. Forgetting them is a common mistake when a network moves to another program.
- **With `--loss ce` the output is a probability per class**, as a softmax is the last step. With `--loss mse` it is the sigmoid output of each class.
- `input` and `output` are float32 tables with any number of rows.
- Operator set 13, which ONNX Runtime reads since version 1.6. The writer (`nn/onnx_export.h`) needs no library.
- Checked: ONNX Runtime 1.26 gives the same numbers as this program for all four activations (largest difference $1.0 \cdot 10^{-7}$, 200 random inputs each), and the same 148 of 150 irises.
- Only the networks of `mlp_train` can be written: linear layers and activations. Language models (`gpt_train`, `charlm_train`) cannot.

### charlm_train
```bash
./build/bin/charlm_train --text data/sample.txt --context 8 --embd 24 --hidden 256 \
    --steps 3000 --lr 0.003 --save charlm.ckpt --prompt "The " --temperature 0.8
```
It also accepts `--tokenizer bpe --vocab N`, `--grad-accum N` and `--state FILE` / `--resume` / `--stop-after N`, with the same meaning as for `gpt_train`.

### gpt_train
```bash
./build/bin/gpt_train --text data/sample.txt --block 64 --layers 4 --heads 4 --embd 64 \
    --batch 16 --steps 2000 --lr 0.001 --save gpt.ckpt --log gpt_log.csv
```

| Option | Default | Description |
|---|---|---|
| `--text` / `--val-text` | data/sample.txt / (none) | training text; validation text. Without `--val-text` the last 10 % of `--text` is held out (section 3.5) |
| `--block` | 64 | context length T (maximum number of positions); with `--init-from` only the training window, at most the checkpoint's block size, which the model keeps (6.21) |
| `--layers` / `--heads` / `--embd` | 4 / 4 / 64 | number of blocks L, heads H, embedding size C (C must be divisible by H) |
| `--batch` | 16 | sequences per step B (B·T tokens per step) |
| `--lr` / `--warmup` | 0.001 / 100 | peak learning rate, warmup steps |
| `--weight-decay` / `--grad-clip` | 0.1 / 1.0 | AdamW decay, maximum gradient norm |
| `--eval-every` / `--eval-batches` | 100 / 8 | evaluation interval, batches per evaluation |
| `--save` | gpt.ckpt | weights with the **lowest validation loss** |
| `--log` | gpt_log.csv | step,lr,train_loss,val_loss,tokens_per_s,elapsed_s (wall-clock seconds since the start of this process; `charlm_train` and `mlp_train` log `elapsed_s` as their last column too) |
| `--top-k` / `--top-p` / `--temperature` | 0 / 1 / 0.8 | sampling settings for the final sample (top-p 1 = off) |
| `--repetition-penalty` / `--no-repeat-ngram` / `--penalize-prompt` | 1 / 0 / off | repetition controls (section 3.7) for the final sample and, with `--chat`, the exact-match score (1 and 0 = off) |
| `--target-val-loss` | (none) | exit code 1 if the best validation loss is above this value |
| `--tie-weights` | off | share `wte` with the output head (section 4.12) |
| `--grad-accum` | 1 | micro-batches per optimizer step; effective batch = `batch × grad-accum` (section 4.13) |
| `--precision` | fp32 | `bf16` or `fp16`: the linear layers multiply 16-bit inputs and weights with float sums and keep 16-bit inputs for backward; weights, gradients and AdamW stay float (chapter 2.8.2) |
| `--loss-scale` | 65536 | with `--precision fp16`: start value of the dynamic loss scale (halved after an overflow, which skips that step; doubled after 2000 good steps) |
| `--state` | (none) | save the full training state (weights, AdamW, RNG, progress) at every evaluation |
| `--resume` | off | continue from `--state FILE`; the result is bit-identical to an uninterrupted run |
| `--stop-after` | (none) | stop at the first evaluation at or after this step (for time-limited sessions) |
| `--dropout` | 0 | dropout probability for embeddings, attention weights and residual branches (section 4.15; patent note in 9.5) |
| `--rope` | off | rotary position embeddings instead of the learned `wpe` table (section 4.16); the head size must be even |
| `--tokenizer` / `--vocab` | char / 256 | `bpe` trains a byte-pair-encoding vocabulary of N tokens on the text; `bytebpe` trains a GPT-2-style byte-level one (256 bytes + merges, so N > 256; section 3.3) |

With `--tokenizer bpe` or `bytebpe` the losses are per token, and the time to train the tokenizer is printed. The program also prints the best validation loss **per character**, which is comparable across tokenizers.

The number of threads is controlled with the `OMP_NUM_THREADS` environment variable.

#### Interrupting and resuming a long run
```bash
# session 1: run the 5000-step schedule but stop after step 2000
./build/bin/gpt_train --steps 5000 --state run.state --stop-after 2000
# session 2 (later, or after a crash): continue exactly where it stopped
./build/bin/gpt_train --steps 5000 --state run.state --resume
```
Use the same model and training options in both sessions. The state file stores the parameter names and shapes and refuses a mismatching model. The CSV log is appended to when resuming. If a run is killed, `--resume` continues from the last evaluation.

#### Regularization and modern options
```bash
# RoPE + dropout + BPE, as used for tiny-shakespeare in chapter 6.9
./build/bin/gpt_train --text tinyshakespeare.txt --tokenizer bpe --vocab 512 --rope --dropout 0.1 \
    --block 128 --layers 4 --heads 4 --embd 128 --batch 16 --steps 2000
```

#### Larger effective batches
```bash
# 4 x 16 = 64 sequences per update, with the memory of 16
./build/bin/gpt_train --batch 16 --grad-accum 4 --lr 0.002
```

#### Mixed precision
```bash
# bf16 products: on the GPU about 1.2-1.6x faster, 11-13 % less GPU memory (chapter 6.30)
./build-cuda/bin/gpt_train --text data/tinyshakespeare.txt --block 256 --layers 6 --heads 6 --embd 384 \
    --batch 16 --precision bf16
# fp16 needs loss scaling; the end of the run prints the final scale and the skipped steps
./build-cuda/bin/gpt_train --text data/tinyshakespeare.txt --precision fp16
```
`--precision` applies to the training and the evaluations; the final sample and the `--chat` score decode in fp32 (16-bit products make decoding slower on the CPU, chapter 6.30). A state saved with `--state` records it, and `--resume` refuses another precision. Checkpoints keep float weights and load at any precision. The environment variable `NN_PRECISION` sets the default for programs without the option.

#### A large corpus (TinyStories)
```bash
# 29.4 M parameters from scratch on 2.2 GB of text; about 4.5 hours on an RTX 2000 Ada (chapter 6.31)
./build-cuda/bin/gpt_train --text TinyStoriesV2-GPT4-train.txt --val-text TinyStoriesV2-GPT4-valid.txt \
    --tokenizer bytebpe --vocab 8192 --block 256 --batch 32 --embd 512 --layers 8 --heads 8 \
    --rope --tie-weights --precision bf16 --steps 30000 --warmup 1000 --eval-every 1000 \
    --eval-batches 20 --save ts30m.ckpt --state ts30m.state --prompt "Once upon a time"
```
The text is read whole (files of any size), the tokenizer is trained and the text encoded on all threads in segments (section 3.3), and then the text is freed: the tokens of 2.2 GB take 2.2 GB as 32-bit ids, and the run peaks at 4.6 GB of host memory. Every start, also with `--resume`, trains the same tokenizer again and encodes the text again (about 20 s here). TinyStories (Eldan and Li, 2023) is licensed CDLA-Sharing-1.0 and is not part of this repository; download `TinyStoriesV2-GPT4-train.txt` and `-valid.txt` from the dataset `roneneldan/TinyStories` on Hugging Face.

#### Chat fine-tuning (SFT)
```bash
# synthetic instruction tasks: reverse, sort, upper, add, count, second
./build/bin/chat_tasks --out tasks              # tasks_train/val/test.jsonl (20000/500/1000)
# train a GPT from scratch on the answers (the setting of chapter 6.15)
./build/bin/gpt_train --chat tasks_train.jsonl --chat-val tasks_val.jsonl --block 32 \
    --layers 4 --heads 4 --embd 128 --batch 64 --steps 4000 --warmup 200 --save chat.ckpt
# or fine-tune a text checkpoint: its architecture and tokenizer are kept, chat tokens added
./build/bin/gpt_train --init-from gpt.ckpt --chat tasks_train.jsonl --lr 0.0003 --steps 1000
```
`--chat FILE` replaces `--text`: one conversation per row, and only the answer tokens are trained (section 4.19; `--loss-on all` trains every token for comparison). `--skip-results` leaves out what the program writes when the model is used, `12>>` in `<<7+5=12>>12` (chapter 11.7). Without `--chat-val`, the last 10% of the conversations are held out. The validation loss is always on the answer tokens. At the end, the best checkpoint answers every validation request greedily and the exact-match rate is printed per task; `--target-exact X` makes the exit code 1 below X (used by ctest). Conversations longer than `--block`+1 tokens are cut, and the number of cut ones is printed: choose `--block` so that it is 0.

### lm_generate
```bash
./build/bin/lm_generate --ckpt gpt.ckpt --prompt "Attention " --tokens 400 --temperature 0.8 --top-k 10
./build/bin/lm_generate --ckpt gpt2.ckpt --prompt "The meaning of life is" --tokens 200 --temperature 1 --top-p 0.9   # nucleus
./build/bin/lm_generate --ckpt gpt.ckpt --tokens 400 --no-kv-cache    # full recomputation per token
./build-cuda/bin/lm_generate --ckpt gpt2.ckpt --tokens 400 --kv-device gpu   # KV cache in GPU memory
./build/bin/lm_generate --ckpt gpt.ckpt --prompts "ROMEO:|JULIET:|KING:" --tokens 200   # one batch
```
`--top-p P` samples from the smallest set of most likely tokens whose probabilities add up to P (nucleus sampling, section 3.7); it combines with `--top-k` and `--temperature`. `--repetition-penalty`, `--no-repeat-ngram` and `--penalize-prompt` are the repetition controls of section 3.7, as in `lm_chat`. Characters in `--prompt` that are not in the vocabulary are skipped (a byte-level BPE checkpoint knows every character). The tokenizer (char, BPE or byte-level BPE) is read from the checkpoint. GPT checkpoints use the KV cache by default (section 4.10). With the cache on the GPU and `--top-k 1` (and no repetition controls), the largest logit is found on the GPU and only the token ids come back (chapter 6.36); this needs no option and gives the same text. With `--top-k K` for 1 < K ≤ 1024 (with or without `--top-p`) only the K most likely tokens of each sequence and their logits come back, and the text is again the same (chapter 6.37). The output is identical to `--no-kv-cache` within the first context window; after that the cache is rebuilt (learned positions) or slides (RoPE), and the output may differ. `--prompts` separates several prompts with `|` and generates them as one batch (section 4.17). `--kv-device auto|cpu|gpu` says where the KV cache lives and the generation steps run. `auto` (the default) takes the GPU in a CUDA build with a usable GPU when one token costs at least $2^{23}$ multiply-adds in the weight products ($12 L C^2 + V C$), and the CPU otherwise. `gpu` fails in a CPU build. `lm_chat` takes the same option. `--gpu-steps plain|fused|graph` (`lm_generate`, GPT checkpoints) chooses how a step with the cache on the GPU is launched: one kernel per layer operation, fused kernels, or fused kernels replayed from a CUDA graph (the default; section 4.10, chapter 6.33). The three give the same numbers; the option is there for measurements. `--gen-precision fp32|bf16|fp16` (`lm_generate`, GPT checkpoints) sets the format of the weights that fused and graph steps read: `bf16` and `fp16` keep a 16-bit copy of the products' weights on the GPU, read half the bytes per token and change the logits by the rounding (section 4.10, chapter 6.34). It needs the cache on the GPU and fails with `--gpu-steps plain`; with the cache on the CPU it has no effect. `lm_generate` prints the number of generated tokens per second and where the cache was to stderr. Older checkpoints load unchanged: options added later default to off, and version-1 files are read as character checkpoints.

#### Attention maps
```bash
./build/bin/lm_generate --ckpt gpt.ckpt --prompt "ROMEO: But soft, what light" --attention-out att.json
python tools/plot_attention.py att.json att.png --layers 0,3   # needs matplotlib
```
`--attention-out` runs the prompt once through a GPT checkpoint in evaluation mode and writes the attention weights of every layer and head as JSON: `{"model", "layers", "heads", "tokens": [...], "attention": [layer][head][t][s]}`. Row `t` is the query position and sums to 1; entries with `s > t` are 0 because of the causal mask. Prompts longer than the context keep their last `block_size` tokens. `tools/plot_attention.py` draws one heatmap per (layer, head); Python is only needed for the plot, not for the C++ project. An example is in chapter 6.10.

### lm_eval
```bash
./build/bin/lm_eval --ckpt gpt.ckpt --text data/heldout.txt                          # the whole file
./build/bin/lm_eval --ckpt gpt.ckpt --text data/tinyshakespeare.txt --val-fraction 0.1   # the training split
./build/bin/lm_eval --ckpt gpt.ckpt --text data/tinyshakespeare.txt --val-fraction 0.1 --stride 64
```
`lm_eval` predicts every token of the text after the first exactly once and prints the average loss in nats per token, the perplexity e^loss, bits per token and **bits per character** (the total loss in bits divided by the characters of the scored tokens). Bits per character does not depend on the tokenizer, so it compares a character checkpoint with a BPE one. The training programs only estimate the validation loss from 8 fixed random batches; chapter 6.16 compares the two.

- `--val-fraction F` scores only the last F of the tokens: the same validation split that `gpt_train` and `charlm_train` hold out on that file (they use 0.1).
- GPT checkpoints are scored in windows of the context length. By default the windows do not overlap, so the first token of each window has no context. `--stride S` moves the window by S tokens and scores only the tokens no earlier window scored, so every token gets at least context − S tokens of context, at about context/S times the cost.
- Character MLP checkpoints score each token from the n tokens before it, padded on the left as in generation.
- Characters that the checkpoint's tokenizer does not know are skipped, with a warning that says how many.
- `--dump-tokens F` writes the token ids of the whole text to F, one per line (used to compare the GPT-2 tokenizer with the reference, chapter 6.18).
- `--precision bf16` or `fp16` scores with 16-bit products in the linear layers (chapter 2.8.2), to see what the rounding costs a trained model (chapter 6.30).
- `--batch N` windows go through the model at once, but never more than fit `--max-memory G` GiB (default 2): one forward pass keeps the logits, every layer's attention weights and the block activations, about 1.6 GiB per 1,024-token window of GPT-2 small, so GPT-2 is scored one window at a time. The output line `batch` shows the number used. The result does not depend on it.

### gpt2_import
```bash
# from https://huggingface.co/openai-community/gpt2: model.safetensors (548 MB), vocab.json, merges.txt
./build/bin/gpt2_import --dir external/gpt2 --out gpt2.ckpt            # 124 M parameters, context 1024
./build/bin/lm_generate --ckpt gpt2.ckpt --prompt "The meaning of life is" --tokens 60 --temperature 1 --top-p 0.9
./build/bin/lm_eval --ckpt gpt2.ckpt --text data/sample.txt
python tools/gpt2_reference.py external/gpt2 data/sample.txt   # the same numbers from Hugging Face transformers
```
`gpt2_import` reads GPT-2's `vocab.json` and `merges.txt` into a byte-level BPE tokenizer (section 3.3) and `model.safetensors` (float32) into a `MiniGPT` with learned positions and tied weights, and writes an ordinary checkpoint (498 MB for GPT-2 small) that `lm_generate` and `lm_eval` read. `gpt_train --init-from gpt2.ckpt` fine-tunes it; `--block 256` shortens the training window to save memory (chapter 6.21). GPT-2's Conv1D matrices are stored as [in, out] and are transposed; the names are listed in `include/nn/models/gpt2_import.h`. The larger GPT-2 models (`gpt2-medium`, `-large`, `-xl`) have the same layout; the number of heads is taken as n_embd / 64 unless `--heads` is given, and `--block N` keeps only the first N positions. The weights are released by OpenAI under a modified MIT licence; they are not part of this repository.

KoGPT2 (`skt/kogpt2-base-v2`, GPT-2 small trained on Korean) has the same architecture but a `tokenizer.json` instead of `vocab.json` and only `pytorch_model.bin`:
```bash
# from https://huggingface.co/skt/kogpt2-base-v2: config.json, tokenizer.json, pytorch_model.bin (513 MB)
python tools/kogpt2_to_safetensors.py external/kogpt2           # writes external/kogpt2/model.safetensors (needs torch)
./build/bin/gpt2_import --dir external/kogpt2 --out kogpt2.ckpt  # spbpe tokenizer, vocabulary 51,200
./build/bin/lm_eval --ckpt kogpt2.ckpt --text ko_test.txt
python tools/kogpt2_reference.py external/kogpt2 ko_test.txt     # the same loss from transformers
```
The script loads the PyTorch file with `weights_only=True` (no pickled code runs), drops the attention masks and the copy of the tied head, and writes float32 safetensors. When `--dir` has a `tokenizer.json` and no `vocab.json`, `gpt2_import` reads the character BPE with word markers of section 3.3. `lm_eval --dump-tokens ids.txt` with `kogpt2_reference.py --ids ids.txt` compares the token ids. `gpt_train --init-from kogpt2.ckpt --chat ...` uses KoGPT2's own `<usr>`, `<sys>` and `</s>` as the chat tokens (chapter 6.25). KoGPT2 is licensed CC BY-NC-SA 4.0: non-commercial use, and fine-tuned models keep that licence. It is not part of this repository.

### lm_chat
```bash
./build/bin/lm_chat --ckpt chat.ckpt                         # interactive; /reset, /quit
./build/bin/lm_chat --ckpt chat.ckpt --ask "reverse: hello"  # one answer
./build/bin/lm_chat --ckpt chat.ckpt --eval tasks_test.jsonl --show 10   # exact match per task
./build/bin/lm_chat --ckpt ko.ckpt --eval ko_test.jsonl --max-tokens 128 --no-repeat-ngram 4 --answers-out ans.jsonl
python tools/answer_quality.py ans.jsonl   # chrF against the references, repeated phrases
./build/bin/lm_chat --ckpt en.ckpt --eval-set eval/requests_en.jsonl --max-tokens 128 --report-out en.json --answers-out en_ans.jsonl
./build/bin/lm_chat --eval-set eval/requests_ko.jsonl --check-set   # no checkpoint: every reference passes its checks
./build/bin/lm_chat --ckpt calc.ckpt --calculator --show-calls --ask "What is 17 times 23?"   # the model calls a calculator
./build/bin/lm_chat --ckpt models/tools.ckpt --detector yolox_nano.onnx --image street.jpg --ask "How many people are in the picture?"   # an ONNX model counts (chapter 11.6)
```
`--repetition-penalty X` (X > 1) and `--no-repeat-ngram N` work against loops in the answer (section 3.7); they look at the answer's own tokens, and `--penalize-prompt` makes them count the request too. They apply in every mode, `--eval` included (which stays greedy). `--eval` also prints how many answers ran to `--max-tokens` without the end token and how many contain a repeated 4-gram of tokens, and `--answers-out F` writes `{"request", "reference", "answer"}` per line for `tools/answer_quality.py` (chapter 6.26).

Needs a checkpoint written by `gpt_train --chat` (a chat tokenizer). Answers are greedy (`--top-k 1`) unless `--top-k` / `--top-p` / `--temperature` say otherwise, and end at `<|end|>` or after `--max-tokens`. In interactive mode the history is kept and the oldest exchanges are dropped when the prompt and the longest answer would not fit into the context; `--no-history` answers every line on its own. `--eval` prints the wrong answers as `request | expected | generated`. On Windows the apps declare UTF-8 as their code page (`apps/utf8.manifest`, Windows 10 1903 or later), so Korean text in `--ask` and in file names arrives as UTF-8; before chapter 6.25 it arrived in the system code page (CP949 on Korean Windows) and was garbled.
`--eval-set FILE` answers the fixed request set of M6 phase 5 (`eval/requests_en.jsonl`, `eval/requests_ko.jsonl`; format below) greedily, with the repetition controls if given, and checks every answer: *correct*, *partly*, *wrong*, or *unchecked* for open requests that only a person or a stronger model can judge. It prints per category the counts, the score (correct + partly / 2) / checked, the unfinished answers and the mean chrF against the references (the chrF of `tools/answer_quality.py`, computed in C++). `--report-out F` writes the same as JSON together with the checkpoint, the request set's FNV-1a fingerprint, the decoding settings and the command line, so a number can be traced and rerun. `--answers-out F` writes one line per request with its id, category, answer, verdict, chrF and whether it finished. `--batch N` (32) answers N requests together. With `--check-set` and no `--ckpt`, `lm_chat` only reads the set and fails if a reference does not pass its own checks. It also lists, as notes, the include groups that the request already meets, where an answer could pass by repeating the question. Run it after editing a set (chapter 6.38).
`--calculator` lets the model call a calculator while it writes (chapter 6.40). A call is written inline as in the GSM8K solutions: the answer "17 times 23 is <<17*23=391>>391." means the model wrote "17 times 23 is <<17*23=", generation paused there, the program computed `17*23` and appended "391>>", and the model went on. The calculator knows numbers, `+ - * /`, `^` (power), parentheses and `sqrt(x)` (`include/nn/data/calculator.h`); an open call that is no such expression is left to the model. The appended tokens count toward `--max-tokens`, and they continue the answer exactly, also with a Metaspace tokenizer such as KoGPT2's, which would put a space in front of text encoded alone (chapter 6.41). Every mode takes the option. Complete calls are always removed from what is printed and scored, so `--eval` and `--eval-set` compare "17 times 23 is 391." with the reference, which may contain calls too; `--show-calls` prints the answer with its calls (`--ask`, interactive mode), and `--answers-out` adds the answer with its calls as `"raw"` when it had any. `--eval` and `--eval-set` print how many results were appended. `--check-calls` (with `--calculator`) checks every call against the request before computing it: a number of the call that is neither in the request nor the result of an earlier call is replaced by a request number left unused, if exactly as many are left and each pair looks like a miscopy (both integers or both decimals, lengths within one digit, at most half the digits changed; `repair_call_numbers` in `calculator.h`). "760 plus 998 is <<760+98=" becomes "<<760+998=" before the result 1758 is appended. A swap of two digits in a two-digit number changes both digits and is left alone. The counts then include the repaired calls, and `--report-out` records `check_calls` (chapter 6.43). Only a model fine-tuned on answers with calls writes them (`tools/skill_tasks.py --calculator`, section 5.5).

`--pairs-out F` (with `--eval`) writes DPO preference pairs from the model's own mistakes: for every answer that differs from the reference, one line `{"messages", "chosen", "rejected"}` with the reference as chosen and the generated answer as rejected (section 4.20).

### dpo_train
```bash
./build/bin/lm_chat --ckpt sft.ckpt --eval train.jsonl --show 0 --pairs-out pairs.jsonl
./build/bin/lm_chat --ckpt sft.ckpt --eval val.jsonl --show 0 --pairs-out pairs_val.jsonl
./build/bin/dpo_train --ckpt sft.ckpt --pairs pairs.jsonl --pairs-val pairs_val.jsonl \
    --beta 0.5 --lr 3e-5 --sft-weight 1 --batch 32 --steps 500 --save dpo.ckpt
./build/bin/lm_chat --ckpt dpo.ckpt --eval test.jsonl
```
Preference tuning with DPO (section 4.20). The checkpoint must be a chat checkpoint (`gpt_train --chat`); it is the starting point and also the frozen reference model, whose log-probabilities of all pairs are computed once at the start. Pair files are JSON Lines, one object per pair: `"messages"` up to and including the last user message, `"chosen"`, `"rejected"` and an optional `"task"`.

| Option | Default | Meaning |
|---|---|---|
| `--pairs` / `--pairs-val` | (required) / last 10 % | training and validation pairs |
| `--beta` | 0.1 | DPO β: larger keeps the model closer to the reference |
| `--sft-weight` | 0 | adds this times the cross-entropy of the chosen answers |
| `--block` | checkpoint's block | training window; longer conversations are cut (the count is printed) |
| `--batch` | 8 | pairs per step (2 × batch rows) |
| `--steps` / `--lr` / `--warmup` | 200 / 1e-5 / 20 | cosine schedule as in `gpt_train`, down to lr/10 |
| `--weight-decay` / `--grad-clip` | 0 / 1.0 | AdamW decay, maximum gradient norm |
| `--eval-every` | 50 | validation interval |
| `--save` / `--log` | dpo.ckpt / dpo_log.csv | checkpoint with the lowest validation DPO loss; CSV of the evaluations |

Every evaluation prints the validation DPO loss and four diagnostics:

- *accuracy*: the share of pairs the model orders correctly ($z > 0$).
- *margin*: the mean $z$.
- *chosen* and *rejected*: the mean change of the two answers' log-probabilities since the start.

If *chosen* falls, the model is lowering both answers. Chapter 6.27 shows how that affects the scores.

### chat_tasks
```bash
./build/bin/chat_tasks --out tasks --tasks reverse,upper --train 5000 --min-len 3 --max-len 6
```
Writes `PREFIX_train.jsonl`, `PREFIX_val.jsonl` and `PREFIX_test.jsonl`. Every (task, request) pair occurs once over the three files, so validation and test requests are unseen in training. The files are the same on every platform for a given `--seed`.

### nn_bench
```bash
./build/bin/nn_bench --json bench.json          # full (each item repeated for >= 1 s)
./build/bin/nn_bench --quick --json bench.json  # quick run (CI smoke test)
./build-cuda/bin/nn_bench --large               # adds GPT-2-sized layers and a C=384 GPT step
./build-cuda/bin/nn_bench --large --precision bf16   # every linear layer with bf16 products
```

## 5.5 Data formats

### Pattern files (`data/*.dat`), same as the classic format
```
<id> <input1> ... <inputN> <output1> ... <outputM>
1	5.1 	3.5 	1.4 	0.2 	1	0	0
```
Both CRLF and LF line endings are accepted. Outputs are one-hot; the position of the largest value is the class.

| File | Patterns | Inputs | Outputs | Suggested `--layers` |
|---|---|---|---|---|
| iris.dat[^iris] | 150 | 4 | 3 | 4,5,3 |
| twoclass.dat | 242 | 4 | 2 | 4,5,2 |
| cross.dat | 200 | 2 | 2 | 2,10,2 / 2,16,16,2 |

### Text files
Any UTF-8 text works (Korean included). The last 10% is used for validation. To train on a larger public text, download for example tiny-shakespeare (about 1.1 MB, public domain)[^charrnn] and pass it with `--text`:

```bash
curl -L -o data/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
./build/bin/gpt_train --text data/tinyshakespeare.txt --block 128 --layers 4 --heads 4 --embd 128 \
    --batch 16 --steps 2000 --eval-every 200
```
(This data is not included in the repository. Results of these settings are in chapter 6.9. In a network with TLS inspection, use a download tool that trusts the system certificate store, for example PowerShell `Invoke-WebRequest`, instead of disabling certificate checks.)


### Chat files (JSON Lines)
One conversation per line; roles alternate, starting with `user`. `task` is optional and only used to report results per task.

```json
{"task":"reverse","messages":[{"role":"user","content":"reverse: ayikd"},{"role":"assistant","content":"dkiya"}]}
```
Strings may use the JSON escapes (`\n`, `\"`, `\uXXXX`, surrogate pairs); text is UTF-8. A new tokenizer is built from all message contents; with `--init-from`, characters the checkpoint does not know are skipped.

Other fields (such as `id`) are ignored. `tools/dolly_to_chat.py` writes such files from databricks-dolly-15k or a translation with the same fields: `python tools/dolly_to_chat.py databricks-dolly-15k.jsonl dolly --max-chars 900` makes `dolly_train/val/test.jsonl` with the Dolly category as `task` (chapter 6.23). `--ids-from dolly` splits a translation into the same records. `tools/skill_tasks.py` writes synthetic English instructions for the skills the request set finds missing: arithmetic, word problems, answer formats, lists, rewrites and simple classification (`python tools/skill_tasks.py skills --train 8000 --val 300 --test 600 --seed 1`, chapter 6.39). Its templates and words differ from the requests in `eval/`, and the eval items themselves are excluded; arithmetic and word-problem requests of the validation and test files never occur in training, while the small families (formats, lists, rewrites, classification) are drawn freely in every file. With `--calculator` every result of an arithmetic or word-problem answer is written as a calculator call ("Half of 64 is <<64/2=32>>32.", chapter 6.40); the random draws are the same, so the files differ from those without the option only in these answers. `--lang ko` writes the same families in Korean for `eval/requests_ko.jsonl`, with particles that follow the word or number before them ("7 더하기 5는 <<7+5=12>>12입니다.", chapter 6.41). `--arith wide` writes more arithmetic and word problems, with more three-digit operands, square roots of 2 to 31 in four wordings, and word problems with more verbs and containers (chapter 6.42); the verbs and the container of the request set's word problems ("buy", "box") are still left out. `--hold-out FILE ...` keeps the arithmetic and word problems of earlier conversation files out of every split, in any wording: a request whose answer has the same numbers as one in FILE is not drawn. A model trained on the new files can then be scored on the old test file.

### Request sets (JSON Lines)
One request per line, for `lm_chat --eval-set` (M6 phase 5, chapter 6.38):

```json
{"id": "fact-01", "category": "fact", "request": "What is the capital of France?", "reference": "The capital of France is Paris.", "include": [["paris"]], "exclude": ["london", "berlin"]}
```
`id` (unique), `request` and `reference` are required; `category` defaults to `all`. `include` is a list of groups: the answer must contain one alternative of every group. `exclude` lists texts that make an answer wrong. Matching ignores the case of ASCII letters, and an alternative that starts or ends with an ASCII letter or digit only matches where the neighbouring character is not one, so `4` does not match inside `14` and `banana` does not match `bananas` (list both). Korean words match inside longer words, so `서울` matches `서울은`. `"case_sensitive": true` makes ASCII letters match exactly (for a request such as "write 'apple' in capital letters"). `max_words` > 0 limits the answer to that many words (runs of non-space characters): all groups matched but too long is *partly*. A request with neither `include` nor `exclude` is *unchecked* (open), and too long makes it *wrong*. The two sets in `eval/` hold the same 100 requests in English and Korean, written for this repository: 30 facts, 10 arithmetic, 20 format, 15 rewrite, 10 classify and 15 open requests. `eval/README.md` says how to extend them.

---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^charrnn]: A. Karpathy, *char-rnn* (MIT License), https://github.com/karpathy/char-rnn. The text is the works of William Shakespeare (public domain).
[^iris]: R. A. Fisher, "The use of multiple measurements in taxonomic problems," *Annals of Eugenics* 7(2), 179–188, 1936. Data set: Fisher, R. (1936). *Iris* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76 (CC BY 4.0).
