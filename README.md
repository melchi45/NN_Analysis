# NN_Analysis: from a simple neural network to a small GPT

[![CI](https://github.com/melchi45/NN_Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/melchi45/NN_Analysis/actions/workflows/ci.yml)
[![Coverity Scan](https://github.com/melchi45/NN_Analysis/actions/workflows/coverity.yml/badge.svg)](https://github.com/melchi45/NN_Analysis/actions/workflows/coverity.yml)

NN_Analysis is a C++17 project that builds neural networks from scratch, without any machine-learning library. It starts with a network of a few "neurons" that recognizes flowers. It ends with a small GPT, the kind of model behind chat assistants, that learns to write text. Both learn by the same principle, and the code is written to be read.

**New to neural networks?** Go to [How it works, in pictures](#how-it-works-in-pictures). It needs no previous knowledge.

| Stage | What it is | Program | Measured result ([chapter 6](docs/06_results.md)) |
|---|---|---|---|
| 1. Classic | a network in which every neuron and every connection is an object | `classic_train` | 98% of the iris flowers recognized |
| 2. Tensor MLP | the same equations as operations on tables of numbers | `mlp_train` | 98%, the same accuracy |
| 3. Cross-entropy + AdamW | the error measure and the learning rule that language models use | `mlp_train --loss ce --optim adamw` | 98.7% |
| 4. Character model | predicts the next character from a fixed number of previous ones | `charlm_train` | loss 1.90 (pure guessing: 3.89) |
| 5. Mini GPT | predicts the next character and chooses by itself which earlier ones matter | `gpt_train` | loss 1.93 on the small text; 1.60 on a larger one (tiny-shakespeare) with the options of chapter 6.9 |

## Key features

| Area | Features | Programs | Details |
|---|---|---|---|
| **Classic network** | The original node/link back-propagation network without MFC; momentum, epoch training, learned sigmoid steepness | `classic_train` | [1](docs/01_mlp_backprop.md) |
| **Tensor MLP** | Any layer sizes; sigmoid, tanh, ReLU, GELU; MSE or softmax cross-entropy; SGD with momentum or AdamW; the trained network as an ONNX file for other programs (`--onnx`) | `mlp_train` | [2](docs/02_tensor_mlp.md) |
| **Language models** | Character MLP; mini GPT with causal self-attention, learned or rotary positions, weight tying, dropout | `charlm_train`, `gpt_train` | [3](docs/03_language_model.md), [4](docs/04_transformer_gpt.md) |
| **Tokenizers** | Characters, BPE, GPT-2 style byte-level BPE, chat tokens | `gpt_train --tokenizer` | [3](docs/03_language_model.md) |
| **Training** | Cosine schedule, gradient clipping and accumulation, early stopping, mixed precision (bf16, fp16), runs that stop and resume bit for bit | `gpt_train` (all); `charlm_train`, `mlp_train` (resuming, accumulation) | [3](docs/03_language_model.md), [5](docs/05_usage.md) |
| **Pre-trained models** | Imports GPT-2 small (124 M) and the Korean KoGPT2 from `safetensors` files; fine-tuning | `gpt2_import`, `gpt_train --init-from` | [5](docs/05_usage.md) |
| **Chat** | Instruction tuning (SFT) in English and Korean, preference tuning (DPO), calculator calls while answering, with miscopied numbers corrected from the request (`--check-calls`) | `chat_tasks`, `gpt_train --chat`, `dpo_train`, `lm_chat` | [4](docs/04_transformer_gpt.md), [5](docs/05_usage.md) |
| **Generation** | KV cache; temperature, top-k, top-p, repetition controls; several prompts at once; attention maps | `lm_generate`, `lm_chat` | [4](docs/04_transformer_gpt.md) |
| **Evaluation** | Exact loss, perplexity and bits per character; a fixed set of 100 requests in English and Korean | `lm_eval`, `lm_chat --eval-set` | [5](docs/05_usage.md), [eval](eval/README.md) |
| **Video analysis on request** | An MCP server for camera programs: finds and counts people and vehicles, tells who stays too long or looks alike on another camera; single questions answered in a sentence; requests in Korean and English, read by a small GPT trained here (95.0% of 101 hand-written requests, keywords 78.2%); JPEG pictures with an ONNX detector (`-DNN_USE_ONNX=ON`) | `nn_mcp` | [10](docs/10_video_analyst.md) |
| **Tools** | Programs that the language model can call while it writes an answer: a calculator, and counting people and vehicles in a JPEG picture with an ONNX model; only calls that exist can be written | `tool_run`, `lm_chat --detector` | [11](docs/11_tools.md) |
| **Speed** | AVX2 and OpenMP on the CPU; optional CUDA backend (`-DNN_USE_CUDA=ON`) that runs whole GPT training and generation steps on the GPU | `nn_bench` | [5](docs/05_usage.md), [6](docs/06_results.md) |
| **Quality** | Gradient checks of the layers, unit and training regression tests, results that don't depend on the number of threads; CI on Windows, Linux and macOS, with sanitizer builds for memory errors and for data races between threads | `ctest` | [7](docs/07_ci.md) |

**Not included:** image layers (convolution, pooling) and video streams. The library itself works on numbers and text; only `nn_mcp`, `tool_run` and `lm_chat` can look at single pictures, with the optional ONNX Runtime.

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

## How it works, in pictures

This part explains the program to a reader who knows nothing about neural networks or C++. It has five views of the same program:

| View | Question it answers | Compare it to |
|---|---|---|
| [1. Architecture](#1-architecture-which-parts-exist) | Which parts exist, and which part uses which? | the floor plan of a building |
| [2. Flow](#2-flow-what-happens-in-which-order) | What happens, step by step? | a recipe |
| [3. Classes](#3-classes-what-the-parts-are-made-of) | What is each part made of? | the parts list of a construction kit |
| [4. Sequence](#4-sequence-who-talks-to-whom) | Who asks whom for what, and when? | the script of a conversation |
| [5. Call stack](#5-call-stack-who-is-waiting-for-whom) | While the smallest calculation runs, who is waiting for it? | a chain of people who delegated a task |

All names in the diagrams are the real names in the source code. [Chapter 8](docs/08_diagrams.md) has 37 more sections with diagrams for readers who want every detail (GPU, tokenizers, chat training and more).

### Words to know first

| Word | Meaning in everyday language |
|---|---|
| **Model** | A very long calculation with many adjustable numbers in it. Text goes in, a prediction comes out. |
| **Parameter** (weight) | One of the adjustable numbers, like a dial on a mixing desk. The default mini GPT has 210,432 of them. At the start they are random, so its predictions are nonsense. |
| **Token** | A piece of text with a number. Here, by default, one character is one token. With the bundled text, `The cat` becomes `20 30 27 1 25 23 42`: `T` is 20, `h` is 30, the space is 1. Computers calculate with numbers, not with letters. |
| **Tensor** | A table of numbers. Everything the model calculates is a table. |
| **Forward pass** | Running the calculation from the input to the prediction. |
| **Loss** | One number that says how wrong the prediction was. 0 is perfect, higher is worse. |
| **Gradient** | For every dial: in which direction, and how strongly, the loss changes when the dial is turned. |
| **Backward pass** (back-propagation) | The calculation that finds all gradients. It walks through the model from the end to the start. |
| **Optimizer** | The part that turns every dial a little, in the direction that makes the loss smaller. |
| **Training** | Repeating forward pass, loss, backward pass and turning the dials, thousands of times. |
| **Checkpoint** | A file with all dials of a trained model, like a saved game. |
| **Layer** | One step of the long calculation. Layers are stacked, and each one works on the result of the one before. |

The whole project rests on one idea: **to write text, guess the next character again and again; to learn guessing, compare each guess with real text and correct the dials a little.**

### 1. Architecture: which parts exist

```mermaid
flowchart TB
    subgraph FILES["1 - Files you provide"]
        TXT["Text to learn from<br/>data/sample.txt"]
        DAT["Tables of measurements<br/>data/iris.dat"]
    end

    subgraph APPS["2 - Programs you start (apps/)"]
        CT["classic_train"]
        MT["mlp_train"]
        TR["charlm_train, gpt_train,<br/>dpo_train"]
        GEN["lm_generate, lm_chat,<br/>lm_eval"]
        MCP["nn_mcp"]
    end

    subgraph CLASSIC["Stage 1 library (classic/)"]
        CN["Neurons and connections<br/>as single objects"]
    end

    subgraph NN["Stages 2 to 5: the nn library (include/nn, src)"]
        DATA["3 - data/<br/>text to numbers and back,<br/>cutting out exercises"]
        MODELS["4 - models/<br/>complete networks:<br/>make_mlp, CharMLP, MiniGPT"]
        LAYERS["5 - layers/<br/>single calculation steps:<br/>Linear, attention, ..."]
        TRAIN["6 - loss, optim<br/>how wrong? how to improve?"]
        CORE["7 - Tensor<br/>tables of numbers"]
        KERNEL["8 - ops, gemm<br/>fast multiplication<br/>of tables"]
        ANALYST["11 - analyst/<br/>answers questions<br/>about cameras"]
    end

    HW["9 - Processor (CPU)<br/>or, optionally, graphics card (CUDA)"]
    CKPT[("10 - Checkpoint file<br/>gpt.ckpt")]

    DAT --> CT
    DAT --> MT
    TXT --> TR
    CT --> CN
    MT --> DATA
    MT --> MODELS
    MT --> TRAIN
    TR --> DATA
    TR --> MODELS
    TR --> TRAIN
    TR -->|"saves"| CKPT
    CKPT -->|"is loaded by"| GEN
    GEN --> DATA
    GEN --> MODELS
    MODELS --> LAYERS
    LAYERS --> CORE
    LAYERS --> KERNEL
    TRAIN --> CORE
    KERNEL --> HW
    CAM["12 - Camera program<br/>wisenet-camera-discovery"] <-->|"question and answer"| MCP
    MCP --> ANALYST
    ANALYST -->|"reads the question with"| MODELS
```

**How to read it.** A box is a part of the project. A large frame groups parts that belong together. An arrow `A → B` means "A uses B" or, for files, "goes into".

**What you see, from top to bottom.** Think of a restaurant:

- **Files (1) are the ingredients.** `sample.txt` is a short English text. `iris.dat` lists 150 flowers: four measurements of each flower, and which of three species it is.
- **Programs (2) are the cooks.** Each one is a separate command you type. The `..._train` programs *learn*. `lm_generate`, `lm_chat` and `lm_eval` *use* what was learned: they write text, answer requests and measure quality.
- **`data/` (3) prepares the ingredients.** It replaces characters with numbers, and numbers with characters at the end. It also cuts small exercises out of the long text, because the model learns from short pieces.
- **`models/` (4) holds the complete dishes.** `MiniGPT` is a whole network. It does not calculate much itself; it says which steps come in which order.
- **`layers/` (5) holds the single cooking steps.** Each layer does one kind of calculation and can do it in both directions: forward (make a prediction) and backward (find out who caused the error).
- **`loss` and `optim` (6) are the taster and the teacher.** The loss says how bad the result is. The optimizer corrects the dials.
- **`Tensor` (7) is the container** in which all numbers are kept and passed on.
- **`ops` and `gemm` (8) are the kitchen machines.** Most of the work of a neural network is multiplying large tables of numbers. This is the heavy work, so it has its own, highly tuned code.
- **The processor or graphics card (9)** does the actual arithmetic. The graphics card is optional and only makes things faster.
- **The checkpoint (10) is the finished recipe.** Training writes it, and the programs that write text read it. This is why you train once and can generate text as often as you like.
- **The camera part (11, 12) is a side kitchen.** `nn_mcp` answers questions such as "which cameras show people?" for another program. A small GPT made with this project (4) reads the question if its checkpoint is given, and fixed rules work out the answer. See [2c](#2c-answering-a-question-about-cameras-nn_mcp).

**Why is it divided like this?** Each part knows only the parts below it. `Linear` does not know that it is inside a GPT, and the multiplication code does not know what a layer is. So each part can be tested alone and replaced without touching the others. The first stage (`classic/`) is completely separate. It shows the same learning principle in its most literal form: every neuron is an object, and every connection is an object with one dial.

### 2. Flow: what happens, in which order

#### 2a. Learning (`gpt_train`)

```mermaid
flowchart TD
    A["1 - Read the text file"] --> B["2 - Give every character a number<br/>CharTokenizer"]
    B --> C["3 - Keep 90% for learning<br/>and 10% for testing<br/>TextDataset"]
    C --> D["4 - Create the model<br/>with random dials<br/>MiniGPT"]
    D --> E{"5 - Time for a test?<br/>every 100 steps<br/>and at the end"}
    E -->|"yes"| F["6 - Measure the loss on text<br/>the model never learns from"]
    F --> G{"7 - Best result so far?"}
    G -->|"yes"| H[("8 - Save the dials<br/>gpt.ckpt")]
    G -->|"no"| I
    H --> I{"9 - All steps done?"}
    E -->|"no"| J
    I -->|"no"| J["10 - Cut 16 random pieces<br/>of 64 characters from the text"]
    J --> K["11 - Forward pass<br/>guess the next character<br/>at every position"]
    K --> L["12 - Loss<br/>compare with the real characters"]
    L --> M["13 - Backward pass<br/>find the share of every dial<br/>in the error"]
    M --> N["14 - Limit very large corrections<br/>clip_grad_norm"]
    N --> O["15 - Turn every dial a little<br/>AdamW"]
    O -->|"next step"| E
    I -->|"yes"| P["16 - Load the best saved model<br/>and write a sample text"]
```

**How to read it.** Start at the top and follow the arrows. A rectangle is an action. A diamond is a question, and the arrow you follow depends on the answer. A cylinder is a file. The numbers are only labels for the explanation below.

**Preparation (1 to 4) happens once.** The program reads the text and makes a list of all different characters in it. The bundled text has 49, so the model chooses between 49 possibilities for every guess. The last 10% of the text is locked away. It is the exam, and the model must never learn from it.

**The learning loop (5 to 15) runs 2,000 times by default.** One round looks like this:

- **Exercise (10).** The program cuts 16 random pieces out of the text. The solution comes for free: it is the same piece, moved by one character. For the input `The ca` the correct answers are `he cat`: after `T` comes `h`, after `Th` comes `e`, and so on. No human has to write solutions. One round gives 16 × 64 = 1,024 small exercises.
- **Guess (11).** For each position the model gives a score to each of the 49 characters. It may only look at earlier characters. Otherwise it could read the answer.
- **Grading (12).** The loss is small if the model gave the correct character a high probability, and large if it did not.
- **Blame (13).** For each of the 210,432 dials, the backward pass works out how much it contributed to the error, and in which direction it should turn.
- **Safety belt (14).** Sometimes one exercise demands an extreme correction that would destroy what was already learned. Such corrections are shortened.
- **Correction (15).** Every dial turns a tiny bit. One round changes almost nothing; thousands of rounds turn nonsense into text.

**Why the tests (5 to 9)?** A pupil can learn the answers by heart without understanding anything. Models do that too; it is called *overfitting*. So every 100 steps the model is tested with the locked-away text, and only the best version is saved. Here is a real run of `gpt_train --eval-every 250` (Ubuntu, GCC, 2 threads, one minute):

| Step | Loss on the learning text | Loss on the test text | What it means |
|---|---|---|---|
| 0 | 3.92 | 3.92 | pure guessing among 49 characters |
| 250 | 2.22 | 2.29 | learns common letters and short words |
| 750 | 1.63 | **1.98** | best exam result: **this version is saved** |
| 1,250 | 1.01 | 2.09 | begins to learn by heart |
| 2,000 | 0.52 | 2.63 | knows the learning text, but the exam gets worse |

The bundled text has only 9,295 characters, about three pages. That is why learning by heart starts so early. A larger text helps more than a larger model ([chapter 6.9](docs/06_results.md)).

#### 2b. Writing text (`lm_generate`)

```mermaid
flowchart TD
    A["1 - Load the dials and the character list<br/>from gpt.ckpt"] --> B["2 - Turn your start text into numbers<br/>for example: The"]
    B --> C["3 - Forward pass over the whole start text<br/>and keep notes (KV cache)"]
    C --> D["4 - Result: one score for<br/>each possible next character"]
    D --> E["5 - Turn the scores into probabilities<br/>temperature, top-k, top-p"]
    E --> F["6 - Draw one character by lot,<br/>likely ones win more often"]
    F --> G["7 - Append it to the text"]
    G --> H{"8 - Long enough?"}
    H -->|"no"| I["9 - Forward pass for the new character only,<br/>with the help of the notes"]
    I --> D
    H -->|"yes"| J["10 - Turn the numbers back into text<br/>and print it"]
```

**How to read it.** The same symbols as before. The loop 4 → 9 → 4 runs once for every character that is written.

**What happens.** The model never plans a sentence. It answers one question only: *which character comes next?* The program appends the answer and asks again. A text of 400 characters needs 400 rounds. Chat assistants work in the same way, with larger pieces than single characters and much larger models.

- **No learning happens here.** The dials stay as they were saved. There is no loss and no backward pass.
- **Scores to probabilities (5).** After `Th` the letter `e` might get 70%, `a` 10%, and so on. *Temperature* controls the courage: a low value almost always takes the favourite, a high value gives outsiders a chance. *Top-k* and *top-p* remove very unlikely characters before the draw.
- **Why draw lots (6)?** If the model always took the favourite, the same start would always give the same text, and the text would often go round in circles. With `--seed` the "random" draw is repeatable.
- **The notes (3 and 9).** For each new character the model must consider everything written so far. Without notes it would calculate the whole text again each time. The *KV cache* keeps the intermediate results, so that only the new character has to be calculated. The text is the same; it only comes much faster.

#### 2c. Answering a question about cameras (`nn_mcp`)

```mermaid
flowchart TD
    A["1 - A camera program sends a question<br/>and a list of objects, or pictures"] --> A2["1b - Only for pictures:<br/>find people and vehicles<br/>Detector (ONNX)"]
    A2 --> B["2 - Replace camera names and times<br/>by short marks<br/>prepare_request"]
    B --> C["3 - Choose the task<br/>RequestModel, a small GPT,<br/>or choose_by_keywords"]
    C --> D["4 - Put names and times back<br/>read_choice"]
    D --> E{"5 - Understood?"}
    E -->|"no"| F["6 - Say so, never guess"]
    E -->|"yes"| G["7 - Recognize who was there before<br/>Session::follow"]
    G --> H["8 - Count, measure the time<br/>or compare<br/>Session::analyze"]
    H --> I["9 - Send the answer"]
    I --> J{"10 - Does the question go on?<br/>for example: who stays too long?"}
    J -->|"yes, new data<br/>every few seconds"| G
    J -->|"no"| K["11 - Finished"]
```

**How to read it.** The same symbols as in 2a.

**What happens.** This program is different from the others: you do not start it to learn or to write. Another program starts it and asks it questions. An example: "tell me if somebody loiters for more than 5 minutes".

- **The question arrives with data (1).** Usually this is a list such as "camera *gate*: one person, here in the picture".
- **Looking at pictures (1b).** If a camera sends a photo (JPEG) instead of a list, a *detector* makes the list. This is a ready-made neural network in a file of the common format ONNX. It is optional: without it, `nn_mcp` says that it cannot look at pictures.
- **Understanding (2 to 4).** "5 minutes" becomes the mark `$1`, and a camera name becomes `@1`. So names and numbers cannot be copied wrongly. Then a small GPT, trained with `gpt_train` for this one purpose, reads the sentence in English or Korean and writes the task in a fixed short form, such as `loiter person $1`. There are four tasks: *find*, *count*, *loiter* (who stays too long?) and *same* (is a similar person on another camera?). If the program was started without this GPT, or if its answer has no valid form, a simple search for known words does the job.
- **Honest (5, 6).** If no task fits, for example for a question about the weather, the answer is "not understood".
- **Recognizing again (7).** To measure how long someone stays, the program must know that the person in this list is the one from a moment ago. It uses the number that the camera program gave to the person. If there is none, it takes the nearest person from the last list. Who is not seen for 10 seconds counts as gone.
- **Deciding (8).** This is counting and comparing by fixed rules and not by the GPT, so the result can be checked. The GPT only chooses *what* to do; it never counts. *Same* compares only clothes and shape. It is a hint and does not identify anybody.
- **Going on (10).** *Find* and *count* are answered at once. *Loiter* and *same* need time, so the camera program keeps sending new lists until it says stop.

[Chapter 10](docs/10_video_analyst.md) has the details and the planned next steps.

### 3. Classes: what the parts are made of

A **class** is a blueprint: it says what a thing *contains* and what it *can do*. The diagrams show one box per blueprint. The name is at the top, then the contents, then the abilities (with brackets, like `forward()`).

Two kinds of connection matter:

- **Hollow triangle: "is a kind of".** `Linear` is a kind of `Layer`, as an apple is a kind of fruit. The triangle points at the general term.
- **Filled diamond: "contains".** A `TransformerBlock` contains a `CausalSelfAttention`, as a car contains an engine. The diamond sits at the owner.

#### 3a. The construction kit: layers

```mermaid
classDiagram
    direction TB
    class Tensor {
        shape
        numbers
        add_()
        scale_()
    }
    class Parameter {
        name
        value : Tensor
        grad : Tensor
    }
    class Module {
        parameters()
        zero_grad()
        set_training()
    }
    class Layer {
        <<abstract>>
        forward(x)
        backward(dy)
    }
    class Linear {
        weight : Parameter
        bias : Parameter
    }
    class GELU {
        no parameters
    }
    class LayerNorm {
        gamma : Parameter
        beta : Parameter
    }
    class Embedding {
        weight : Parameter
        forward(ids)
        backward(dy)
    }
    class CausalSelfAttention {
        qkv : Linear
        proj : Linear
    }
    class TransformerBlock {
        ln1, ln2 : LayerNorm
        attn : CausalSelfAttention
        fc, fc_proj : Linear
        gelu : GELU
    }
    Parameter *-- "2" Tensor
    Module <|-- Layer
    Module <|-- Embedding
    Layer <|-- Linear
    Layer <|-- GELU
    Layer <|-- LayerNorm
    Layer <|-- CausalSelfAttention
    Layer <|-- TransformerBlock
    Linear *-- Parameter
    LayerNorm *-- Parameter
    Embedding *-- Parameter
    CausalSelfAttention *-- "2" Linear
    TransformerBlock *-- "2" LayerNorm
    TransformerBlock *-- CausalSelfAttention
    TransformerBlock *-- "2" Linear
    TransformerBlock *-- GELU
```

**The basics:**

- **`Tensor`** is a table of numbers plus its size, for example "49 rows, 64 columns".
- **`Parameter`** is a table of dials. It holds *two* tables of the same size. `value` has the current position of each dial. `grad` has the correction that the last backward pass asks for. The optimizer reads `grad` and changes `value`.
- **`Module`** is "anything that can have dials". Its most important ability is to list all of them (`parameters()`), however deeply they are nested.
- **`Layer`** is a module with a promise: it can calculate `forward` and it can pass the blame `backward`. Because every layer keeps this promise, layers can be plugged together like building bricks. *Abstract* means that it is only a promise, and that the concrete layers fill it with life.

**The bricks:**

- **`Embedding`** is a dictionary. It translates the number of a character into a list of 64 numbers that describe the character. What these numbers mean is not given by anyone; the model finds useful descriptions during training. Its input is a list of character numbers and not a table, so it is a `Module` but not a `Layer`.
- **`Linear`** is the classic layer of neurons. Each output is a weighted sum of all inputs, and the weights are dials. Nearly all calculation happens here.
- **`GELU`** is a bend. Weighted sums alone can only describe straight-line relations, and stacking them gives nothing new. The bend between two `Linear` layers makes complicated relations possible.
- **`LayerNorm`** is a volume control. It brings numbers that became very large or very small back to a common range, so that the next step can work with them.
- **`CausalSelfAttention`** is the heart of a GPT. For each character it decides which *earlier* characters matter now, and collects information from them. For example, the vowel after `th` depends mostly on these two letters and hardly on the word before. To do so, each character gets a *question* ("what am I looking for?"), a *label* ("what do I offer?") and a *content*. Questions that match a label get a large share of its content. In the literature these are called query, key and value, hence the name `qkv`. *Causal* means: looking ahead is forbidden.
- **`TransformerBlock`** combines these bricks into one round of thinking: first *collect* information from other characters (attention), then *process* it (`fc`, `gelu`, `fc_proj`). The result is added to the input and does not replace it, so nothing gets lost on the way.

#### 3b. The finished machines: models, tokenizers and teachers

```mermaid
classDiagram
    direction TB
    class LanguageModel {
        <<abstract>>
        next_token_logits()
        begin_generation()
        continue_generation()
    }
    class CharMLP {
        forward()
        backward()
    }
    class MiniGPT {
        wte, wpe : Embedding
        blocks : TransformerBlock
        ln_f : LayerNorm
        lm_head : Linear
        cache : KVCache
        forward()
        backward()
    }
    class TransformerBlock {
        4 by default
    }
    class Tokenizer {
        <<abstract>>
        encode(text)
        decode(numbers)
    }
    class CharTokenizer
    class BpeTokenizer
    class ByteBpeTokenizer
    class SpBpeTokenizer
    class ChatTokenizer
    class SoftmaxCrossEntropy {
        forward()
        backward()
    }
    class Optimizer {
        <<abstract>>
        step()
        zero_grad()
    }
    class SGD
    class AdamW
    class Parameter {
        value
        grad
    }
    LanguageModel <|-- CharMLP
    LanguageModel <|-- MiniGPT
    MiniGPT *-- "n_layer" TransformerBlock
    LanguageModel ..> Parameter : has many
    Tokenizer <|-- CharTokenizer
    Tokenizer <|-- BpeTokenizer
    Tokenizer <|-- ByteBpeTokenizer
    Tokenizer <|-- SpBpeTokenizer
    Tokenizer <|-- ChatTokenizer
    Optimizer <|-- SGD
    Optimizer <|-- AdamW
    Optimizer ..> Parameter : changes
    SoftmaxCrossEntropy ..> LanguageModel : grades the scores of
```

**How to read it.** The dotted arrow means "works with", without containing it.

- **`LanguageModel`** is the promise "give me text, and I give you scores for the next token". Two models keep it. `CharMLP` (stage 4) always looks at a fixed number of previous characters, 8 by default. `MiniGPT` (stage 5) looks at up to 64 and weighs them by itself. Because both keep the same promise, `lm_generate` works with either one and does not need to know which it is.
- **`MiniGPT`** is an assembly line. `wte` says *which* character it is, `wpe` says *at which place* it stands, the blocks think about it one after another, `ln_f` evens out the numbers, and `lm_head` turns the result into one score per possible character.
- **`Tokenizer`** translates between text and numbers. `CharTokenizer` uses single characters. The `...Bpe...` tokenizers use frequent groups of letters as one token, which makes texts shorter for the model. `ChatTokenizer` adds marks such as "the user speaks now" and "the answer ends here".
- **`SoftmaxCrossEntropy`** is the grader. It turns scores into probabilities and measures how much probability the right character got.
- **`Optimizer`** is the teacher that turns the dials. `SGD` with momentum is the simple classic: go downhill and keep some of the speed. `AdamW` also remembers, for each dial, how strongly it was corrected so far, and adjusts the size of the step. The optimizer knows nothing about language or layers. It sees only a long list of dials with their corrections.

### 4. Sequence: who talks to whom

#### 4a. One round of learning

```mermaid
sequenceDiagram
    autonumber
    participant Main as gpt_train<br/>(the director)
    participant Data as TextDataset<br/>(the exercises)
    participant Model as MiniGPT<br/>(the pupil)
    participant Loss as SoftmaxCrossEntropy<br/>(the grader)
    participant Adam as AdamW<br/>(the teacher)

    Main->>Adam: set_lr(), zero_grad()
    Note over Adam: wipe the old corrections
    Main->>Data: sequence_batch(16 pieces, 64 characters)
    Data-->>Main: x = the text, y = the same text one character later
    Main->>Model: forward(x)
    Note over Model: embedding, 4 blocks, output scores
    Model-->>Main: 1,024 x 49 scores
    Main->>Loss: forward(scores, y)
    Loss-->>Main: loss, one number
    Main->>Loss: backward()
    Loss-->>Main: how each score should change
    Main->>Model: backward(changes)
    Note over Model: the same path in reverse,<br/>every dial notes its correction
    Model-->>Main: done
    Main->>Main: clip_grad_norm(): shorten extreme corrections
    Main->>Adam: step()
    Adam->>Model: turn every dial a little
```

**How to read it.** Each column is one participant. Time runs from top to bottom. A solid arrow is a request ("please do this"). A dashed arrow is the answer. The numbers give the order.

**What happens.** `gpt_train` is a director who does not calculate but tells everyone when it is their turn:

- **Clean up (1).** The teacher sets the size of the next correction and wipes the notes of the last round. If this were forgotten, old corrections would be added to new ones.
- **Fetch an exercise (2, 3).** `x` is the exercise and `y` is the solution. The model only gets `x`.
- **Guess (4, 5).** The model returns scores for all 16 × 64 = 1,024 positions at once, 49 scores for each.
- **Grade (6, 7).** Only the grader sees the solution `y`. It returns the loss, the single number that the whole training tries to make smaller.
- **Ask for the reason (8, 9).** The grader now says in detail what would have been better: "this score should be higher, those should be lower".
- **Pass the blame back (10, 11).** The model hands this information from the last layer to the first. Each layer works out two things: how its own dials should change, and what it would have needed from the layer before it.
- **Correct (12 to 14).** Extreme corrections are shortened, then the teacher turns the dials.

Note who knows what: the model never sees the solution, the grader knows nothing about the dials, and the teacher knows nothing about text. Each one does a single job.

#### 4b. Writing two characters

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant App as lm_generate
    participant Tok as Tokenizer<br/>(the translator)
    participant Gen as generate()<br/>(the writer)
    participant Model as MiniGPT<br/>(the trained model)
    participant Dice as sample_token()<br/>(the draw)

    You->>App: start text "The "
    App->>App: load_language_model("gpt.ckpt")
    App->>Tok: encode("The ")
    Tok-->>App: 20, 30, 27, 1
    App->>Gen: generate(model, numbers, length)
    Gen->>Model: begin_generation(20, 30, 27, 1)
    Note over Model: reads the whole start text<br/>and keeps notes (KV cache)
    Model-->>Gen: 49 scores
    Gen->>Dice: scores, temperature
    Dice-->>Gen: 25
    Note over Gen: 25 is the letter c
    Gen->>Model: continue_generation(25)
    Note over Model: calculates only the new character
    Model-->>Gen: 49 scores
    Gen->>Dice: scores, temperature
    Dice-->>Gen: 23
    Note over Gen: 23 is the letter a
    Gen-->>App: 20, 30, 27, 1, 25, 23
    App->>Tok: decode(numbers)
    Tok-->>App: "The ca"
    App-->>You: The ca
```

**How to read it.** The same symbols as in 4a. The drawn letters `c` and `a` are an example; another `--seed` draws others.

**What happens.** You only talk to `lm_generate`. Behind it, three specialists work together. The translator speaks both "text" and "numbers". The model only knows numbers, and it only ever gives scores. The draw makes the decision.

Look at the difference between steps 6 and 10. The first request contains the whole start text, the second only one new character. That is the effect of the notes: `begin_generation` reads everything once, and `continue_generation` then adds one character at a time. For a longer text, steps 10 to 13 simply repeat.

If you choose `--top-k`, `--top-p` or `--temperature`, only the draw changes. The model itself gives the same scores for the same text.

#### 4c. A question that takes time (`nn_mcp`)

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Camera program
    participant Srv as nn_mcp<br/>(the reception)
    participant Req as RequestModel<br/>or keywords<br/>(the interpreter)
    participant Ses as Session<br/>(the observer)

    Cam->>Srv: analyze: "person longer than 5 minutes?" + objects
    Srv->>Srv: prepare_request(): 5 minutes becomes $1
    Srv->>Req: person longer than $1?
    Req-->>Srv: loiter person $1
    Srv->>Srv: read_choice(): $1 is 300 seconds
    Srv->>Ses: create, then analyze(objects)
    Note over Ses: person 1 is new, the clock starts
    Ses-->>Srv: nobody is there that long
    Srv-->>Cam: "Nothing found", session s1, goes on
    loop every few seconds
        Cam->>Srv: analyze: session s1 + new objects
        Srv->>Ses: analyze(objects)
        Note over Ses: still person 1, the time goes on
        Ses-->>Srv: a match after 300 seconds
        Srv-->>Cam: who, where, for how long
    end
    Cam->>Srv: stop: session s1
    Note over Srv: the observer is dismissed,<br/>everything it knew is forgotten
    Srv-->>Cam: stopped
```

**How to read it.** The same symbols as in 4a. The frame marked *loop* is repeated until the camera program stops it.

**What happens.** The reception (`nn_mcp`) takes the message and checks that it is complete. The interpreter turns the sentence into a clear task, and this happens only once. Then the reception hires an observer for this task, a `Session`, and gives the camera program its name, `s1`. From then on the sentence is not needed any more: `s1` and the new data are enough.

The observer is the only one with a memory. It knows who came when. That is why it can answer a question that no single list could answer. The memory exists only while the program runs, and it is deleted with `stop` or after 10 minutes without a message.

### 5. Call stack: who is waiting for whom

When a part of a program needs something, it *calls* another part and waits until that part is done. This one may call the next, and so on. The list of all parts that are waiting at one moment is the **call stack**. Think of a manager who asks a department head, who asks a team leader, who asks a worker. While the worker works, the three others wait. When the worker is done, the results travel back up, one person at a time.

The following stacks were recorded with a debugger that stopped the running programs (`gpt_train` and `lm_generate`, CPU build). They are not drawn from imagination.

#### 5a. Forward: the model makes a guess

```mermaid
flowchart TB
    A["1 - main()<br/>apps/gpt_train.cpp"]
    B["2 - MiniGPT::forward()<br/>src/models/minigpt.cpp"]
    C["3 - TransformerBlock::forward()<br/>src/layers/transformer_block.cpp"]
    D["4 - CausalSelfAttention::forward()<br/>src/layers/attention.cpp"]
    E["5 - Linear::forward()<br/>src/layers/linear.cpp"]
    F["6 - ops::linear_forward()<br/>src/ops.cpp"]
    G["7 - cpu_linear_forward()<br/>src/ops.cpp"]
    H["8 - gemm::gemm()<br/>src/gemm.cpp<br/>multiplies and adds"]
    A -->|"guess the next characters"| B
    B -->|"block 1 of 4, your turn"| C
    C -->|"collect information<br/>from earlier characters"| D
    D -->|"make questions, labels, contents"| E
    E -->|"multiply my dials with the input"| F
    F -->|"small job: take the processor"| G
    G -->|"multiply these two tables"| H
    H -.->|"results go back up, level by level"| A
```

**How to read it.** The topmost box called the second, which called the third, and so on. At this moment, only the lowest box works and all others wait. The text on an arrow is the order that is passed down. The dotted arrow stands for the way back. Below each name is the file where you find it.

**What you see.** Each level translates a big question into a smaller one. At the top it is about language ("guess the next characters"). Level 4 is about relations between characters. Level 6 only sees tables of numbers. Levels 5 and 6 also decide who does the work: in a build with CUDA, large tables go to the graphics card, and small ones stay on the processor. Level 8 does nothing but multiply and add, and it does not know that it is helping to write a text.

**This is one moment out of many.** When `gemm` is finished, level 7 returns to 6, 6 to 5, and `CausalSelfAttention` continues with its next step. Then the block calls its other layers, and then the next block starts. One forward pass of the default model goes through a `Linear` layer 17 times: 4 times in each of the 4 blocks, plus once for the final scores. During a test (step 6 in [2a](#2a-learning-gpt_train)) there is one more level, `Evaluate()`, between 1 and 2.

#### 5b. Backward: the model looks for the cause of the error

```mermaid
flowchart TB
    A["1 - main()<br/>apps/gpt_train.cpp"]
    B["2 - MiniGPT::backward()<br/>src/models/minigpt.cpp"]
    C["3 - TransformerBlock::backward()<br/>src/layers/transformer_block.cpp"]
    D["4 - CausalSelfAttention::backward()<br/>src/layers/attention.cpp"]
    E["5 - Linear::backward()<br/>src/layers/linear.cpp"]
    F["6 - ops::linear_backward()<br/>src/ops.cpp"]
    G["7 - cpu_linear_backward()<br/>src/ops.cpp"]
    H["8 - gemm::gemm()<br/>src/gemm.cpp<br/>multiplies and adds"]
    A -->|"the scores should<br/>have been like this"| B
    B -->|"last block first"| C
    C -->|"what was your share?"| D
    D -->|"what was your share?"| E
    E -->|"my corrections, and<br/>those for the layer before me"| F
    F -->|"small job: take the processor"| G
    G -->|"multiply these two tables"| H
    H -.->|"corrections go back up, level by level"| A
```

**How to read it.** As in 5a. Compare the two pictures: the same classes, in the same levels, with `backward` instead of `forward`, and at the bottom even the same function.

**What you see.** Every layer has its own `backward()`, written by hand, next to its `forward()`. There are two differences to 5a:

- **The order is reversed.** `MiniGPT::forward()` starts with block 1. `MiniGPT::backward()` starts with the output scores and then takes the *last* block first. To find the cause of an error you start where the error shows up and walk back to where it came from.
- **Each layer delivers two results.** It works out corrections for *its own* dials and writes them next to the dials (`grad`). It also tells the layer before it what that one should have delivered. This second result keeps the chain going until the very first layer.

This is the famous *back-propagation*. That these formulas are correct is checked by an automatic test (`test_gradcheck`): it turns dials by a tiny amount, measures how the loss really changes, and compares this with the calculated value.

#### 5c. Writing: one new character

```mermaid
flowchart TB
    A["1 - main()<br/>apps/lm_generate.cpp"]
    B["2 - generate()<br/>src/models/language_model.cpp"]
    C["3 - MiniGPT::continue_generation()<br/>src/models/minigpt.cpp"]
    D["4 - MiniGPT::forward_incremental()<br/>src/models/minigpt.cpp"]
    E["5 - MiniGPT::forward_packed()<br/>src/models/minigpt.cpp"]
    F["6 - TransformerBlock::forward_cached_packed()<br/>src/layers/transformer_block.cpp"]
    G["7 - CausalSelfAttention::forward_cached_packed()<br/>src/layers/attention.cpp"]
    H["8 - CausalSelfAttention::attend_cached()<br/>src/layers/attention.cpp<br/>compares the new character<br/>with the notes"]
    A -->|"write 400 characters"| B
    B -->|"which one comes next?"| C
    C -->|"only one is new"| D
    D -->|"one text, one new character"| E
    E -->|"block 1 of 4, your turn"| F
    F -->|"collect information,<br/>use your notes"| G
    G -->|"once per attention head"| H
    H -.->|"scores go back up, level by level"| A
```

**How to read it.** As in 5a. This stack belongs to step 9 of [2b](#2b-writing-text-lm_generate).

**What you see.** From level 3 on, the program takes another way than in training: the functions with `cached` in their names. They use the notes of the earlier characters (the KV cache) and calculate only the new one. Level 5 is called *packed* because it can also continue several texts at once; here it is only one. The *attention heads* of level 7 are several observers who look at the same text at the same time, each for something different. The default model has 4 of them in each block.

There is no `backward` anywhere in this stack. Writing text only uses the dials and never changes them.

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
| [docs/11_tools.md](docs/11_tools.md) | **tools a language model may call**: the registry, where ONNX runs in this program, and how the language model and ONNX are connected |

Every chapter cites its sources in footnotes at the point where a method is introduced.

**Theory guide.** [NN_Analysis theory guide: from back-propagation to a mini GPT](https://claude.ai/artifact/6kuqpnDAXxmGL9YDNPNzun) is study material built from chapters 1–9 and the source code. It walks through the five stages (back-propagation and momentum; tensors and gradient checking; softmax CE, AdamW and tokens; attention and the mini GPT; compute and bottlenecks). Each chapter has learning goals, intuition, a derivation, a code map and check questions with answers. Interactive graphs, 3D plots and animations go with the key equations, the questions and their answers. Chapter 4 follows the chat models up to the fixed request set, skill instructions and calculator calls in English and Korean (chapters 6.38–6.41), chapter 5 the performance work up to top-k selection on the GPU (chapter 6.37), and the guide ends with a revision history.

## Design principles

- **Explicit math.** Every layer has a hand-written `backward()` that matches a derivation in `docs/` and is checked against numerical derivatives.
- **Reproducible.** A portable random-number generator, a fixed file format and race-free parallel loops give results that do not depend on the number of threads.
- **No dependencies.** C++17 and the standard library are enough. OpenMP (several processor cores) and CUDA (graphics card) are optional.

## What comes next

- Larger models and longer training runs on tiny-shakespeare
- Video analysis on request: try it with real cameras, and run the picture detector on a graphics card ([chapter 10](docs/10_video_analyst.md))
- Tools for the language model: a model that has read much text before (GPT-2, KoGPT2) should choose the tool. The small one trained from nothing is not better than rules ([chapter 11.7](docs/11_tools.md))

[TEST.md](TEST.md) (Korean) lists what still has to be tried by hand: with a graphics card, in a browser on Windows, and with real cameras.

[ROADMAP.md](ROADMAP.md) has the full status: what is finished and where it was measured, the order of the next steps, and how each one is accepted.

## Layout

```
classic/include/nn_classic/  stage 1: the original node/link network (header-only)
include/nn/, src/            stages 2–5: tensor library (tensor, layers, data, models, optim, loss)
apps/                        classic_train, mlp_train, charlm_train, gpt_train, dpo_train, gpt2_import, lm_generate, lm_chat, lm_eval, chat_tasks, nn_bench, nn_mcp, request_eval, tool_run, tool_eval
tests/                       unit tests, gradient checks, training regression tests (ctest)
data/                        iris.dat, twoclass.dat, cross.dat, sample.txt
eval/                        fixed request set for the chat models, in English and Korean (chapter 6.38)
examples/classic_nets/       saved classic networks: iris.net, twoclass.net, cross.net
tools/                       figures in docs/ (plot_attention.py, plot_cpu_vs_cuda.py + run_cpu_vs_cuda.ps1, make_neuron_matrix_svg.py),
                             GPT-2/KoGPT2 references and conversion, Dolly to chat format,
                             skill instructions (skill_tasks.py), answer quality, Unicode tables,
                             tool choice: training data (tool_tasks.py) and the whole experiment (train_tools.py)
docs/                        chapters 1–9 (derivations, usage, results, CI, diagrams, references) and images/
.github/workflows/           ci.yml, benchmark.yml, coverity.yml
```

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
