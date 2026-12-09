# 5. Building and using the programs

## 5.1 Requirements

| Item | Version |
|---|---|
| CMake | 3.16 or newer |
| C++ compiler | C++17 (MSVC 2019+, GCC 8+, Clang 7+, AppleClang) |
| OpenMP | optional (used automatically when available) |
| External libraries | none |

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
| `NN_BUILD_TESTS` | ON | build the tests and the `nn_f64` (double) library |
| `CMAKE_BUILD_TYPE` | Release | for single-configuration generators (Make/Ninja) |

AppleClang on macOS has no OpenMP by default. After `brew install libomp` CMake may find it; otherwise the project is built single-threaded.

## 5.3 Directory layout

```
CMakeLists.txt
classic/include/nn_classic/   stage 1: the original node/link network (header-only, kept for learning)
include/nn/                   stage 2+: headers of the tensor library
  tensor.h random.h ops.h module.h loss.h optim.h serialize.h args.h
  layers/   linear activations sequential embedding layernorm attention transformer_block
  data/     pattern_dataset tokenizer text_dataset
  models/   mlp char_mlp minigpt language_model
src/                          library implementation
apps/                         executables (table below)
tests/                        unit tests, gradient checks, training regression tests (ctest)
data/                         iris.dat, twoclass.dat, cross.dat, sample.txt
examples/classic_nets/        .net files saved by the original application
docs/                         this documentation
.github/workflows/            CI, Coverity
```

## 5.4 Programs

Every program prints its options with `--help`. They assume they are run from the repository root (the default data paths are `data/...`).

| Program | Stage | Purpose |
|---|---|---|
| `classic_train` | 1 | train a pattern file with the original node/link BP network |
| `mlp_train` | 2·3 | tensor MLP: MSE/SGD (original settings) or CE/AdamW |
| `charlm_train` | 4 | train the character MLP language model and print a sample |
| `gpt_train` | 5 | train the mini GPT and print a sample |
| `lm_generate` | 4·5 | generate text from a saved checkpoint (char_mlp/gpt) |
| `nn_bench` | 5 | measure matrix-product GFLOP/s and GPT training speed, write JSON |

### classic_train
```bash
./build/bin/classic_train --data data/iris.dat --layers 4,5,3 --lr 0.45 --momentum 0.9 \
    --tolerance 0.5 --algo epoch --target-acc 0.95 --seed 1
./build/bin/classic_train --data data/cross.dat --layers 2,10,2 --max-epochs 20000
```
- `--algo epoch`: `Epoch_BP_Link` (the default of the original application); `--algo online`: `BP_Link`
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

### charlm_train
```bash
./build/bin/charlm_train --text data/sample.txt --context 8 --embd 24 --hidden 256 \
    --steps 3000 --lr 0.003 --save charlm.ckpt --prompt "The " --temperature 0.8
```

### gpt_train
```bash
./build/bin/gpt_train --text data/sample.txt --block 64 --layers 4 --heads 4 --embd 64 \
    --batch 16 --steps 2000 --lr 0.001 --save gpt.ckpt --log gpt_log.csv
```

| Option | Default | Description |
|---|---|---|
| `--block` | 64 | context length T (maximum number of positions) |
| `--layers` / `--heads` / `--embd` | 4 / 4 / 64 | number of blocks L, heads H, embedding size C (C must be divisible by H) |
| `--batch` | 16 | sequences per step B (B·T tokens per step) |
| `--lr` / `--warmup` | 0.001 / 100 | peak learning rate, warmup steps |
| `--weight-decay` / `--grad-clip` | 0.1 / 1.0 | AdamW decay, maximum gradient norm |
| `--eval-every` / `--eval-batches` | 100 / 8 | evaluation interval, batches per evaluation |
| `--save` | gpt.ckpt | weights with the **lowest validation loss** |
| `--log` | gpt_log.csv | step,lr,train_loss,val_loss,tokens_per_s |
| `--top-k` / `--temperature` | 0 / 0.8 | sampling settings for the final sample |
| `--target-val-loss` | (none) | exit code 1 if the best validation loss is above this value |
| `--tie-weights` | off | share `wte` with the output head (section 4.12) |
| `--grad-accum` | 1 | micro-batches per optimizer step; effective batch = `batch × grad-accum` (section 4.13) |
| `--state` | (none) | save the full training state (weights, AdamW, RNG, progress) at every evaluation |
| `--resume` | off | continue from `--state FILE`; the result is bit-identical to an uninterrupted run |
| `--stop-after` | (none) | stop at the first evaluation at or after this step (for time-limited sessions) |

The number of threads is controlled with the `OMP_NUM_THREADS` environment variable.

#### Interrupting and resuming a long run
```bash
# session 1: run the 5000-step schedule but stop after step 2000
./build/bin/gpt_train --steps 5000 --state run.state --stop-after 2000
# session 2 (later, or after a crash): continue exactly where it stopped
./build/bin/gpt_train --steps 5000 --state run.state --resume
```
Use the same model and training options in both sessions. The state file stores the parameter names and shapes and refuses a mismatching model. The CSV log is appended to when resuming. If a run is killed, `--resume` continues from the last evaluation.

#### Larger effective batches
```bash
# 4 x 16 = 64 sequences per update, with the memory of 16
./build/bin/gpt_train --batch 16 --grad-accum 4 --lr 0.002
```

### lm_generate
```bash
./build/bin/lm_generate --ckpt gpt.ckpt --prompt "Attention " --tokens 400 --temperature 0.8 --top-k 10
./build/bin/lm_generate --ckpt gpt.ckpt --tokens 400 --no-kv-cache    # full recomputation per token
```
Characters in `--prompt` that are not in the vocabulary are skipped. GPT checkpoints use the KV cache by default (section 4.10). The output is identical to `--no-kv-cache` within the first context window and may differ after the cache has been rebuilt. Checkpoints from before weight tying existed load unchanged (`tie_weights` defaults to 0).

### nn_bench
```bash
./build/bin/nn_bench --json bench.json          # full (each item repeated for >= 1 s)
./build/bin/nn_bench --quick --json bench.json  # quick run (CI smoke test)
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
    --batch 32 --steps 5000 --eval-every 250
```
(This data is not included in the repository. Larger data reduces overfitting and improves the generated text.)

---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^charrnn]: A. Karpathy, *char-rnn* (MIT License), https://github.com/karpathy/char-rnn. The text is the works of William Shakespeare (public domain).
[^iris]: R. A. Fisher, "The use of multiple measurements in taxonomic problems," *Annals of Eugenics* 7(2), 179–188, 1936. Data set: Fisher, R. (1936). *Iris* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76 (CC BY 4.0).
