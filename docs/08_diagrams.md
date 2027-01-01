# 8. Diagrams: architecture, flows, sequences and call stacks

This chapter shows the structure and the runtime behaviour of the project as [Mermaid](https://mermaid.js.org/) diagrams, which GitHub renders directly.[^mermaid] Each diagram is followed by an explanation of what it shows and how to read it. Function and class names are the real ones from the source, so every box can be looked up in the code. New to neural networks or C++? Start with [How it works, in pictures](../README.md#how-it-works-in-pictures) in the README, which explains the five main views in everyday language.

| # | Diagram | Type | Question it answers |
|---|---|---|---|
| 8.1 | Stage evolution | flowchart | How did the project grow from the MFC app to a GPT? |
| 8.2 | Component architecture | flowchart | Which modules exist and who depends on whom? |
| 8.3 | Class architecture | class diagram | How are layers, models and optimizers related? |
| 8.4 | Classic vs. tensor representation | flowchart | What does "node/link objects → tensors" mean concretely? |
| 8.5 | Mini GPT model architecture | flowchart | What happens to a batch of token IDs, with tensor shapes? |
| 8.6 | Transformer block internals | flowchart | How do LayerNorm, attention, the MLP and the residuals connect, forward and backward? |
| 8.7 | Causal self-attention data flow | flowchart | How are Q, K, V, the mask and the heads combined? |
| 8.8 | Training loop | flowchart | What does `gpt_train` do every step, including evaluation and early stopping? |
| 8.9 | Text generation | flowchart | How does sampling turn a model into a text writer? |
| 8.10 | One training step | sequence | Which objects talk to each other during one optimizer step? |
| 8.11 | Checkpoint save and load | sequence | How is a model written to disk and rebuilt by `lm_generate`? |
| 8.12 | CI pipeline | sequence | What happens on GitHub after a push? |
| 8.13 | Forward call stack | call stack | What is on the stack while the GPT computes logits? |
| 8.14 | Backward call stack | call stack | In which order are the gradients computed? |
| 8.15 | Classic call stack | call stack | How does the original node/link network learn one pattern? |
| 8.16 | Generation with a KV cache | sequence | What is computed per token with and without the cache? |
| 8.17 | Interrupting and resuming training | flowchart | What is saved, and why is a resumed run bit-identical? |
| 8.18 | BPE training and encoding | flowchart | How are merges learned and applied? |
| 8.19 | Batched generation | sequence | How are several prompts generated together? |
| 8.20 | Model options | flowchart | Where do dropout, RoPE and weight tying act in the model? |
| 8.21 | CUDA backend architecture | flowchart | Which parts run on the GPU, and how do tensors reach it? |
| 8.22 | Where an operation runs; tensor states | flowchart, state diagram | When does an operation move to the GPU, and when are values copied? |
| 8.23 | One training step with CUDA | sequence | What stays on the GPU during a step, and what still crosses the bus? |
| 8.24 | CUDA call stacks | call stack | What is on the stack for a GPU product, a download and a kernel launch? |
| 8.25 | One cell of Y is one neuron on one sample | flowchart | Why does one matrix product replace the neuron-by-neuron loops of chapter 1? |
| 8.26 | Chat fine-tuning and answering | flowchart | Which tokens are trained in a conversation, and how does an answer end? |
| 8.27 | DPO preference tuning | flowchart | Where do the pairs come from, what is frozen, and how does one DPO step get its gradient? |
| 8.28 | The cache-blocked matrix multiplication on the CPU | flowchart | How do the packing, the blocks and the micro-kernel fit into the caches, and why are the sums the same for any number of threads? |
| 8.29 | Causal attention as blocked matrix products on the CPU | flowchart | How does attention use the blocked products, skip the masked triangle, and still give cached decoding the same bits? |
| 8.30 | One Linear layer with 16-bit products | flowchart | What is rounded to bf16 / fp16, what stays float, and how does fp16 loss scaling skip an overflow? |
| 8.31 | One generation step with the KV cache on the GPU | flowchart | What goes up, what stays on the GPU, and which two kernels replace the host cache in every layer? |
| 8.32 | A decoding step: fused launches and its CUDA graph | flowchart | When is a step recorded, what does a replay upload, and when does it fall back to plain launches? |
| 8.33 | Generation with 16-bit weights | flowchart | Which operands are 16-bit, when are the copies made, and what stays float? |
| 8.34 | How a step's logits leave the GPU | flowchart | When does only the token id come back, when all logits, and which path keeps the same tokens? |
| 8.35 | Top-k candidates selected on the GPU | flowchart | How is the k-th largest logit found, what comes back, and when does a sequence take the full path? |
| 8.36 | Scoring the fixed request set | flowchart | How is an answer judged correct, partly, wrong or left open, and what does a report contain? |
| 8.37 | Calculator calls during generation | flowchart | When does generation pause, what does the program append, and what is scored? |

---

## 8.1 Stage evolution

```mermaid
flowchart LR
    M["Original MFC app<br/>dialog + oscilloscope<br/>Windows only"]
    S1["Stage 1: classic<br/>node/link objects<br/>CLI classic_train<br/>CMake, bugs fixed"]
    S2["Stage 2: tensor MLP<br/>Tensor, Linear, Sigmoid<br/>MSE + SGD momentum"]
    S3["Stage 3: CE + AdamW<br/>softmax cross-entropy<br/>AdamW, clipping<br/>gradient checks"]
    S4["Stage 4: char MLP LM<br/>tokenizer, Embedding<br/>next-character prediction<br/>checkpoints, sampling"]
    S5["Stage 5: mini GPT<br/>LayerNorm, attention<br/>transformer blocks<br/>benchmark"]
    M -->|"remove MFC"| S1
    S1 -->|"same equations<br/>as matrices"| S2
    S2 -->|"LM loss and<br/>optimizer"| S3
    S3 -->|"text as data"| S4
    S4 -->|"replace fixed window<br/>with attention"| S5
```

**How to read it.** Each box is one stage of the project and one commit on the branch. An arrow is labelled with the single idea that the next stage adds. Each stage keeps everything from the previous one:

- **Original → Stage 1**: the dialog, the oscilloscope control and the Visual Studio project files are removed. The neural network headers are kept unchanged in spirit (only bugs fixed) and are driven from the command line by `classic_train`, which re-implements the old `OScopeThread::Run()` loop.
- **Stage 1 → 2**: the *mathematics* stays the same (sigmoid, squared error, momentum), but instead of one object per neuron and per weight, a layer is a weight matrix and the forward pass is a matrix product. The test `mlp_iris_classic_settings` shows that the accuracy is the same.
- **Stage 2 → 3**: the loss and the optimizer that every language model uses (softmax cross-entropy and AdamW) are added, together with gradient checks that prove that every hand-written backward pass is correct.
- **Stage 3 → 4**: the input becomes text. A tokenizer maps characters to IDs and an embedding maps IDs to vectors. The model is still an MLP, but it now predicts the next character.
- **Stage 4 → 5**: the fixed window of the MLP is replaced by causal self-attention inside transformer blocks. The result is a small GPT with the same architecture family as GPT-2.[^gpt2][^patent_p1]

---

## 8.2 Component architecture

```mermaid
flowchart TB
    subgraph APPS["apps/ (executables)"]
        CT["classic_train"]
        MT["mlp_train"]
        CLT["charlm_train"]
        GT["gpt_train"]
        LG["lm_generate"]
        NB["nn_bench"]
    end

    subgraph CLASSIC["classic/include/nn_classic (header-only, stage 1)"]
        CB["Base.h, Common.h<br/>Base_Node, Base_Link, LList"]
        CBP["BackProp.h, EpochBP.h, GenBP.h<br/>BP_Node, BP_Link, BackProp_Network"]
        CP["Pattern.h"]
    end

    subgraph LIB["nn library: include/nn + src (stages 2 to 5)"]
        subgraph MODELS["models/"]
            MLP["mlp.h make_mlp"]
            CM["CharMLP"]
            GPT["MiniGPT"]
            LMI["LanguageModel<br/>generate, save/load"]
        end
        subgraph LAYERS["layers/"]
            LIN["Linear"]
            ACT["Sigmoid, Tanh, ReLU, GELU"]
            SEQ["Sequential"]
            EMB["Embedding"]
            LN["LayerNorm"]
            ATT["CausalSelfAttention"]
            BLK["TransformerBlock"]
        end
        subgraph DATA["data/"]
            PD["PatternDataset"]
            TOK["CharTokenizer"]
            TXD["TextDataset"]
        end
        subgraph CORE["core"]
            TEN["Tensor, Parameter"]
            RNG["Rng"]
            OPS["ops: linear_forward/backward,<br/>softmax_row"]
            MOD["Module, Layer"]
            LOSS["MSELoss, SoftmaxCrossEntropy"]
            OPT["SGD, AdamW,<br/>clip_grad_norm, cosine_lr"]
            SER["serialize: NNCK checkpoints"]
            ARGS["Args"]
        end
    end

    OMP[("OpenMP<br/>optional")]

    CT --> CBP
    CT --> CP
    CBP --> CB
    MT --> MLP
    MT --> PD
    CLT --> CM
    CLT --> TXD
    GT --> GPT
    GT --> TXD
    LG --> LMI
    NB --> GPT
    NB --> LIN
    APPS --> ARGS
    APPS --> LOSS
    APPS --> OPT

    MLP --> SEQ
    MLP --> LIN
    MLP --> ACT
    CM --> EMB
    CM --> LIN
    GPT --> EMB
    GPT --> BLK
    GPT --> LN
    BLK --> ATT
    BLK --> LN
    BLK --> LIN
    ATT --> LIN
    CM --> LMI
    GPT --> LMI
    LMI --> SER
    LMI --> TOK
    TXD --> RNG
    TOK --> SER

    LIN --> OPS
    LAYERS --> MOD
    MOD --> TEN
    OPS --> TEN
    LOSS --> OPS
    OPT --> TEN
    OPS -.-> OMP
```

**How to read it.** Boxes are source components; an arrow `A --> B` means "A uses B" (A includes B's header and calls it). The dotted arrow to OpenMP means the dependency is optional.

- **Two independent libraries.** `nn_classic` (stage 1) and `nn` (stages 2–5) do not depend on each other. `classic_train` is the only program that uses the classic headers. This keeps the original code intact as a reference while the new library is free to use a different design. The only shared file is `include/nn/args.h`, the command-line parser.
- **Layered library.** Inside `nn` the dependencies point downward only:
  1. `models/` combine layers into complete networks (`make_mlp`, `CharMLP`, `MiniGPT`).
  2. `layers/` implement one operation each, with its forward and backward pass.
  3. `core` provides the data type (`Tensor`, `Parameter`), the hot loops (`ops`), losses, optimizers, random numbers and serialization.
  Nothing in `core` knows about layers or models, which keeps the low-level code easy to test (`test_core`).
- **`LanguageModel` is the hub for text.** `CharMLP` and `MiniGPT` both implement it, and `generate`, `save_language_model` and `load_language_model` only talk to that interface. That is why a single program, `lm_generate`, can generate from either kind of checkpoint.
- **Apps own the training loop.** Losses and optimizers are used directly by the apps rather than hidden inside the models. The training loop (`zero_grad → forward → loss → backward → clip → step`) is therefore visible in one place in each program.
- **OpenMP only touches the kernels.** Parallel loops are confined to `ops` and a few layer loops (GELU, LayerNorm, attention, softmax). Building without OpenMP changes speed, not results.

---

## 8.3 Class architecture

```mermaid
classDiagram
    direction TB
    class Tensor {
        -vector~int~ shape_
        -vector~real~ data_
        +rows() int
        +cols() int
        +reshape(shape)
        +add_(other)
    }
    class Parameter {
        +string name
        +Tensor value
        +Tensor grad
    }
    class Module {
        +collect_parameters(out)
        +parameters() vector~Parameter*~
        +zero_grad()
        +num_parameters() size_t
    }
    class Layer {
        <<abstract>>
        +forward(x) Tensor
        +backward(dy) Tensor
        +name() string
    }
    class Linear {
        +Parameter weight
        +Parameter bias
        +init_normal(rng, std)
    }
    class Sequential {
        -vector~LayerPtr~ layers_
        +add(layer)
    }
    class Embedding {
        +Parameter weight
        +forward(ids, shape) Tensor
        +backward(dy)
    }
    class LayerNorm {
        +Parameter gamma
        +Parameter beta
    }
    class CausalSelfAttention {
        +Linear qkv
        +Linear proj
        +attention() Tensor
    }
    class TransformerBlock {
        +LayerNorm ln1
        +CausalSelfAttention attn
        +LayerNorm ln2
        +Linear fc
        +GELU gelu
        +Linear fc_proj
    }
    class Activation["Sigmoid / Tanh / ReLU / GELU"]
    class LanguageModel {
        <<abstract>>
        +type() string
        +config() map
        +vocab_size() int
        +context_size() int
        +next_token_logits(context) Tensor
    }
    class CharMLP {
        +forward(ids, B) Tensor
        +backward(dlogits)
    }
    class MiniGPT {
        +forward(ids, B, T) Tensor
        +backward(dlogits)
    }
    class Optimizer {
        <<abstract>>
        #vector~Parameter*~ params_
        +step()
        +zero_grad()
        +set_lr(lr)
    }
    class SGD
    class AdamW {
        -vector~Tensor~ m_
        -vector~Tensor~ v_
    }

    Parameter *-- Tensor : value and grad
    Module <|-- Layer
    Module <|-- Embedding
    Module <|-- LanguageModel
    Layer <|-- Linear
    Layer <|-- Activation
    Layer <|-- Sequential
    Layer <|-- LayerNorm
    Layer <|-- CausalSelfAttention
    Layer <|-- TransformerBlock
    LanguageModel <|-- CharMLP
    LanguageModel <|-- MiniGPT
    Linear *-- Parameter
    Embedding *-- Parameter
    LayerNorm *-- Parameter
    Sequential o-- Layer : owns many
    CausalSelfAttention *-- Linear
    TransformerBlock *-- LayerNorm
    TransformerBlock *-- CausalSelfAttention
    TransformerBlock *-- Linear
    CharMLP *-- Embedding
    CharMLP *-- Linear
    MiniGPT *-- Embedding : wte, wpe
    MiniGPT *-- TransformerBlock : n_layer
    MiniGPT *-- LayerNorm : ln_f
    MiniGPT *-- Linear : lm_head
    Optimizer <|-- SGD
    Optimizer <|-- AdamW
    Optimizer ..> Parameter : updates value from grad
```

**How to read it.** Hollow triangles (`<|--`) are inheritance, filled diamonds (`*--`) are composition (the owner contains the part as a member), the hollow diamond (`o--`) is ownership through pointers, and the dotted arrow is a "uses" relation.

- **Everything trainable is a `Module`.** The only thing a module must do is `collect_parameters`: append pointers to its `Parameter`s (and its children's). `parameters()`, `zero_grad()` and `num_parameters()` are built on top of it. A checkpoint is simply the list returned by `parameters()`, in that order.
- **`Layer` adds the tensor-to-tensor contract**: `forward(x)` stores what it needs and returns the output; `backward(dy)` returns `dL/dx` and *adds* `dL/dθ` into each `Parameter::grad`. Because gradients are accumulated, `zero_grad()` must be called before every step. Accumulation is what makes shared weights (for example the same `Linear` applied at all `B·T` positions) correct.
- **`Embedding` is a `Module` but not a `Layer`**, because its input is a list of integer IDs, not a tensor.
- **Composition mirrors the math.** A `TransformerBlock` *contains* two `LayerNorm`s, one `CausalSelfAttention` (which contains two `Linear`s) and the MLP (`fc`, `gelu`, `fc_proj`). `MiniGPT` contains the embeddings, `n_layer` blocks, the final `LayerNorm` and the `lm_head`. The parameter names in checkpoints follow this tree (for example `h1.attn.qkv.weight`).
- **Optimizers know nothing about layers.** An optimizer receives a flat `vector<Parameter*>` and updates `value` from `grad`. `AdamW` keeps two extra tensors per parameter (`m_`, `v_`). This separation is the replacement for `BP_Link::Update_Weight()` of the classic code.

---

## 8.4 Classic vs. tensor representation

```mermaid
flowchart LR
    subgraph OLD["Classic: one object per neuron and per weight"]
        direction LR
        I1(("Input_Node x1")) -- "BP_Link w11" --> H1(("BP_Hidden_Node h1"))
        I1 -- "BP_Link w21" --> H2(("BP_Hidden_Node h2"))
        I2(("Input_Node x2")) -- "BP_Link w12" --> H1
        I2 -- "BP_Link w22" --> H2
        H1 -- "BP_Link" --> O1(("BP_Output_Node y1"))
        H2 -- "BP_Link" --> O1
    end
    subgraph NEW["Tensor: one object per layer"]
        direction LR
        X["X: Tensor N x 2<br/>all patterns of a batch"] --> L1["Linear 2 to 2<br/>weight: Tensor 2 x 2<br/>bias: Tensor 2"]
        L1 --> A1["Sigmoid"]
        A1 --> L2["Linear 2 to 1<br/>weight: Tensor 1 x 2"]
        L2 --> Y["Y: Tensor N x 1"]
    end
    OLD -. "same equations,<br/>different bookkeeping" .-> NEW
```

**How to read it.** Both sides compute exactly the same 2-2-1 network.

- **Left (classic)**: every circle is a heap-allocated node object and every arrow is a heap-allocated `BP_Link` object holding one weight. Nodes keep linked lists (`LList`) of their input and output links. The forward pass of `h1` walks its input-link list and adds `Weighted_In_Value()` of each link, so the number of objects and pointer jumps grows with the number of weights.
- **Right (tensor)**: a layer is one object with one contiguous weight matrix. The forward pass for **all N patterns of a batch** is one call to `ops::linear_forward`, a tight loop that the compiler can vectorize and OpenMP can split across cores.
- **What stays the same**: the weights, the activation function and the gradient formulas. Chapter 2 shows that `dL/dW = Gᵀ X` is just the classic `δ_k · a_j` written for all neurons and patterns at once. This is the step that makes models with hundreds of thousands of weights practical.

---

## 8.5 Mini GPT model architecture

```mermaid
flowchart TB
    IDS["token ids<br/>B x T integers"] --> WTE["wte: Embedding V x C<br/>token vectors"]
    POS["positions 0 .. T-1"] --> WPE["wpe: Embedding T_max x C<br/>position vectors"]
    WTE --> ADD(("+"))
    WPE --> ADD
    ADD -->|"x: B x T x C"| B0["TransformerBlock h0"]
    B0 -->|"B x T x C"| B1["TransformerBlock h1"]
    B1 -->|"B x T x C"| BD["..."]
    BD -->|"B x T x C"| BL["TransformerBlock h(L-1)"]
    BL --> LNF["ln_f: LayerNorm C"]
    LNF --> HEAD["lm_head: Linear C to V<br/>no bias"]
    HEAD -->|"logits: B x T x V"| CE["SoftmaxCrossEntropy<br/>targets = ids shifted by one"]
    CE --> LOSS(["scalar loss"])
    HEAD -->|"last position only"| SAMPLE["generate: softmax, sample<br/>next token"]
```

**How to read it.** Data flows from top to bottom; edge labels give the tensor shape at that point (B = batch size, T = sequence length, C = embedding size, V = vocabulary size).

1. **Embeddings.** Each token ID selects a row of `wte`, and each position 0..T−1 selects a row of `wpe`. Their sum gives every position a vector that encodes both *which* character it is and *where* it is. Without `wpe` the model could not tell "ab" from "ba", because attention itself is order-independent.
2. **Transformer blocks.** `n_layer` identical blocks (default 4) each map `B×T×C` to `B×T×C`. The shape never changes inside the stack, which is what makes the residual connections possible (8.6).
3. **Output head.** `ln_f` normalizes the final vectors and `lm_head` projects each of the `B·T` positions to `V` scores (logits) for the next character.
4. **Two consumers of the logits.** During training, `SoftmaxCrossEntropy` compares *every* position with the following token (the target sequence is the input shifted by one), so one batch yields `B·T` training examples. During generation only the logits of the last position are used to sample the next token (8.9).

With the defaults (V=49, T=64, L=4, C=64) this network has 210,432 parameters (section 4.8).

---

## 8.6 Transformer block internals (forward and backward)

```mermaid
flowchart TB
    subgraph FWD["Forward: TransformerBlock::forward"]
        direction TB
        X["x"] --> LN1["ln1: LayerNorm"]
        LN1 --> ATT["attn: CausalSelfAttention"]
        ATT --> R1(("+"))
        X -->|"residual 1"| R1
        R1 -->|"h"| LN2["ln2: LayerNorm"]
        LN2 --> FC["fc: Linear C to 4C"]
        FC --> GELU["gelu: GELU"]
        GELU --> FCP["fc_proj: Linear 4C to C"]
        FCP --> R2(("+"))
        R1 -->|"residual 2"| R2
        R2 --> Y["y"]
    end
    subgraph BWD["Backward: TransformerBlock::backward"]
        direction TB
        DY["dy"] --> BFCP["fc_proj.backward"]
        BFCP --> BGELU["gelu.backward"]
        BGELU --> BFC["fc.backward"]
        BFC --> BLN2["ln2.backward"]
        BLN2 --> S2(("+"))
        DY -->|"gradient highway 2"| S2
        S2 -->|"dh"| BATT["attn.backward"]
        BATT --> BLN1["ln1.backward"]
        BLN1 --> S1(("+"))
        S2 -->|"gradient highway 1"| S1
        S1 --> DX["dx"]
    end
```

**How to read it.** The left half is the forward pass, the right half the backward pass of the same block. Circles marked `+` are element-wise additions (`Tensor::add_`).

- **Forward (pre-LayerNorm design).** The input `x` takes two paths: through `ln1 → attention`, and directly to the adder (*residual 1*). The sum `h` again takes two paths: through `ln2 → fc → GELU → fc_proj` (the position-wise MLP, the same kind of network as stage 2) and directly to the second adder (*residual 2*). Each sub-layer therefore only computes a *correction* that is added to the stream.
- **Backward is the mirror image.** The gradient `dy` is sent through the MLP in reverse order (`fc_proj` first) **and** copied unchanged around it (gradient highway 2). Their sum `dh` is then sent through attention and `ln1` and again copied around them. These copies are the "highways": even if a sub-layer's own gradient is tiny, `dx` still receives `dy` unchanged. This is why deep stacks of blocks remain trainable.
- **Where parameter gradients appear.** Every `*.backward` box with parameters (`fc_proj`, `fc`, `ln2`, `attn`, `ln1`) adds into its `Parameter::grad` while it passes `dL/dinput` on. In code, the whole right half is just four lines of `TransformerBlock::backward`.

---

## 8.7 Causal self-attention data flow

```mermaid
flowchart LR
    X["x: B x T x C"] --> QKV["qkv: Linear C to 3C"]
    QKV --> SPLIT{"split into<br/>q, k, v<br/>and H heads"}
    SPLIT -->|"q: B x H x T x hs"| SC["scores = q k^T / sqrt(hs)"]
    SPLIT -->|"k: B x H x T x hs"| SC
    SC --> MASK["causal mask:<br/>keep s up to t,<br/>drop future positions"]
    MASK --> SM["softmax over s<br/>att: B x H x T x T"]
    SM --> WSUM["out = att v"]
    SPLIT -->|"v: B x H x T x hs"| WSUM
    WSUM --> CAT["concatenate heads<br/>B x T x C"]
    CAT --> PROJ["proj: Linear C to C"]
    PROJ --> Y["y: B x T x C"]
```

**How to read it.** `hs = C / H` is the size of one head. Shapes are shown as if the heads had their own axis; in the code they are column slices `h*hs .. (h+1)*hs` of the same `[B,T,3C]` buffer.

1. **One projection, three roles.** A single `Linear(C, 3C)` produces the query, key and value vectors of every position. Splitting the 3C columns gives q, k and v; splitting each of them into H slices gives the heads.
2. **Scores.** For each head[^vaswani], position `t` compares its query with the key of every position `s`. Dividing by `sqrt(hs)` keeps the scores in a range where softmax still has useful gradients.
3. **Causal mask.** Scores for `s > t` (the future) are never computed and their attention weight stays 0. This one rule lets the model train on all T positions in parallel without cheating, and `TestCausality` verifies it bit for bit.
4. **Softmax and weighted sum.** Each row of `att` is a probability distribution over the visible positions. The output of position `t` is the corresponding mix of value vectors: information is *copied* from the positions that matter.
5. **Merge.** The heads are concatenated back to C columns and mixed by `proj`. The attention weights of the last forward pass can be inspected with `CausalSelfAttention::attention()`.

---

## 8.8 Training loop (`gpt_train`)

```mermaid
flowchart TD
    START(["start"]) --> LOAD["read_text_file<br/>CharTokenizer::build<br/>TextDataset: 90% train, 10% val"]
    LOAD --> INIT["MiniGPT model(cfg, rng)<br/>AdamW(params, lr, 0.9, 0.95, wd)"]
    INIT --> LOOP{"step less than<br/>or equal to steps?"}
    LOOP -- no --> DONE["load best checkpoint<br/>generate sample"]
    DONE --> GATE{"best val loss<br/>above target?"}
    GATE -- yes --> FAIL(["exit code 1"])
    GATE -- no --> OK(["exit code 0"])
    LOOP -- yes --> LRS["lr = cosine_lr(step, warmup, steps)"]
    LRS --> EV{"step % eval_every == 0<br/>or last step?"}
    EV -- yes --> EVAL["Evaluate train and val<br/>on fixed batches (seed 4242)"]
    EVAL --> LOG["print and append CSV row"]
    LOG --> BEST{"val lower than<br/>best so far?"}
    BEST -- yes --> SAVE["save_language_model<br/>best_val = val"]
    BEST -- no --> LAST
    SAVE --> LAST{"last step?"}
    EV -- no --> LAST
    LAST -- yes --> DONE
    LAST -- no --> BATCH["sequence_batch: B random windows<br/>x and y = x shifted by one"]
    BATCH --> ZG["opt.zero_grad"]
    ZG --> FW["logits = model.forward(x, B, T)"]
    FW --> CEF["loss = ce.forward(logits, y)"]
    CEF --> BW["model.backward(ce.backward())"]
    BW --> CLIP["clip_grad_norm(params, 1.0)"]
    CLIP --> STEP["opt.step: AdamW update"]
    STEP --> INC["step = step + 1"]
    INC --> LOOP
```

**How to read it.** Diamonds are decisions, rounded boxes are start and end points. The loop on the right-hand side is executed once per optimizer step.

- **Setup.** The text is read (CRLF normalized), the vocabulary is built from the characters that occur, and the token stream is split into a training part and a held-out validation part.
- **Learning-rate schedule.** Every step first computes its learning rate: a linear warmup, then cosine decay to 10% of the peak.
- **Evaluation and early stopping.** Every `eval_every` steps the model is evaluated on a *fixed* set of training and validation batches (a separate RNG with seed 4242, so the numbers are comparable over time). Whenever the validation loss reaches a new minimum, the weights are written to the checkpoint. The file on disk therefore always holds the best model, not the last one, which matters because small data sets overfit (chapter 6).
- **The six-step update** (`zero_grad → forward → loss → backward → clip → step`) is the modern form of the classic `Set_Value → Run → Set_Error → Learn` sequence.
- **Exit code as a quality gate.** With `--target-val-loss`, the program fails if the best validation loss is too high. ctest and the CI training job use this to catch regressions.

`charlm_train` follows the same flow with `window_batch` instead of `sequence_batch` and `CharMLP` instead of `MiniGPT`.

---

## 8.9 Text generation

```mermaid
flowchart TD
    P["prompt text"] --> ENC["CharTokenizer::encode<br/>unknown characters skipped"]
    ENC --> CTX["context = prompt ids"]
    CTX --> MORE{"generated fewer than<br/>max_new_tokens?"}
    MORE -- no --> DEC["CharTokenizer::decode"]
    DEC --> OUT(["text"])
    MORE -- yes --> CROP["crop context to the last<br/>context_size tokens"]
    CROP --> NTL["logits = next_token_logits(context)<br/>forward with B = 1, keep last row"]
    NTL --> REP{"repetition_penalty or<br/>no_repeat_ngram set?"}
    REP -- yes --> PEN["apply_repetition_controls: generated tokens<br/>z/θ or z·θ; banned n-gram ends -1e9<br/>(stop tokens exempt)"]
    REP -- no --> TOPK
    PEN --> TOPK{"top_k set?"}
    TOPK -- yes --> MASKK["set logits outside the k best to -1e9"]
    TOPK -- no --> TEMP
    MASKK --> TEMP["p = softmax_row(logits / temperature)"]
    TEMP --> TOPP{"top_p below 1?"}
    TOPP -- yes --> NUC["keep the most likely tokens until their p adds up to top_p<br/>set the rest to 0"]
    TOPP -- no --> DRAW
    NUC --> DRAW["r = rng.uniform01 x (sum of kept p)<br/>pick first token whose cumulative p exceeds r"]
    DRAW --> APP["append token to context"]
    APP --> MORE
```

**How to read it.** This is `generate()` in `src/models/language_model.cpp`. It works the same way for `CharMLP` and `MiniGPT` because it only uses the `LanguageModel` interface.

- **Autoregression.** The model only ever predicts *one* next token. Writing longer text means feeding each sampled token back as input, so the loop runs once per generated character.
- **Context cropping.** A `MiniGPT` has `block_size` position embeddings, so only the last `block_size` tokens can be used. A `CharMLP` uses exactly its last `n` tokens (padding on the left if the prompt is shorter).
- **Repetition controls first.** With `repetition_penalty` above 1, every token the generation has already produced gets a smaller logit (divided by θ if positive, multiplied if negative); with `no_repeat_ngram` n, a token that would complete an n-gram seen before gets -1e9. They look at the generated tokens only (the prompt too with `penalize_prompt`), never touch the stop tokens, and are off by default (section 3.7, chapter 6.26).
- **Top-k, then temperature, then top-p.** Top-k removes unlikely tokens; temperature then sharpens (below 1) or flattens (above 1) the remaining distribution; top-p (nucleus) keeps the most likely tokens until their probabilities add up to `top_p`, so the number of candidates adapts to the model's confidence. Chapter 6 shows the effect on real samples (6.19 for top-p on GPT-2).
- **Sampling** draws one token in proportion to its probability with inverse-CDF sampling. With the same seed and weights the output is reproducible on every platform, which `test_lm` checks.
- **Cost.** Each iteration runs a full forward pass over the context (no KV cache), so generating with a GPT is O(T²) per token (section 4.10).

---

## 8.10 Sequence: one training step

```mermaid
sequenceDiagram
    autonumber
    participant App as gpt_train main
    participant DS as TextDataset
    participant Optim as AdamW
    participant M as MiniGPT
    participant Blk as TransformerBlock x L
    participant CE as SoftmaxCrossEntropy
    participant P as Parameters

    App->>DS: sequence_batch(kTrain, B, T, rng)
    DS-->>App: x ids, y ids (B*T each)
    App->>Optim: zero_grad()
    Optim->>P: grad = 0 for every parameter
    App->>M: forward(x, B, T)
    M->>M: wte + wpe embeddings
    loop for each block h0 .. h(L-1)
        M->>Blk: forward(x)
        Blk-->>M: x (B x T x C), activations cached
    end
    M->>M: ln_f, lm_head
    M-->>App: logits (B x T x V)
    App->>CE: forward(logits, y)
    CE-->>App: mean loss (probabilities cached)
    App->>CE: backward()
    CE-->>App: dlogits = (p - onehot) / N
    App->>M: backward(dlogits)
    M->>M: lm_head, ln_f backward
    loop for each block h(L-1) .. h0
        M->>Blk: backward(g)
        Blk->>P: add parameter gradients
        Blk-->>M: g for the block below
    end
    M->>P: wte, wpe gradients
    App->>P: clip_grad_norm(params, 1.0)
    App->>Optim: step()
    Optim->>P: value -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * value)
```

**How to read it.** Time runs downward. Solid arrows are calls, dashed arrows are return values, numbers give the order. The `loop` frames show the repeated calls over the blocks.

- **Messages 1–4 (preparation).** A batch is sampled and all gradients are reset. Resetting is necessary because every `backward` *adds* to `Parameter::grad`.
- **Forward (5–10).** `MiniGPT` embeds the tokens and calls the blocks in order. Each block keeps the inputs it will need for its backward pass (cached activations), which is why memory use grows with `B·T·C·L`.
- **Loss (11–14).** The loss object computes the softmax once, keeps the probabilities, and its backward pass is just `(p − onehot)/N`. No exponentials need to be recomputed.
- **Backward (15–20).** The blocks are visited in **reverse** order, and each one writes its parameter gradients into the shared `Parameters` while it hands the input gradient to the block below. The embeddings receive the final gradient last.
- **Update (21–23).** Gradient clipping looks at *all* gradients together (a global norm), and then AdamW updates every parameter from its gradient and its moment estimates. Only this last message changes the model's weights.

---

## 8.11 Sequence: checkpoint save and load

```mermaid
sequenceDiagram
    autonumber
    participant T as gpt_train
    participant LM as language_model.cpp
    participant S as serialize.cpp
    participant F as checkpoint file
    participant G as lm_generate
    participant Tok as CharTokenizer
    participant M as MiniGPT

    Note over T,F: Saving (whenever the validation loss improves)
    T->>LM: save_language_model(path, model, tok)
    LM->>M: type(), config(), parameters()
    LM->>S: save_checkpoint(path, header, tok, params)
    S->>F: "NNCK", version 1, model_type
    S->>F: config key/value pairs
    S->>Tok: save(out)
    Tok->>F: vocabulary code points
    S->>F: per parameter: name, shape, float32 data

    Note over G,M: Loading (in a later process)
    G->>LM: load_language_model(path, tok)
    LM->>S: read_checkpoint_header(path, header, tok)
    S->>F: read magic, version, type, config
    S->>Tok: load(in)
    S-->>LM: header (model_type "gpt"), tokenizer
    LM->>M: new MiniGPT(config_from(header.config), rng)
    LM->>S: load_checkpoint_params(path, model.parameters())
    S->>F: read names, shapes, values
    S->>S: check every name and shape
    S-->>LM: weights copied into the model
    LM-->>G: unique_ptr LanguageModel
    G->>M: generate(...) uses next_token_logits
```

**How to read it.** The upper half happens inside the training program, the lower half in a separate `lm_generate` process, possibly on another machine.

- **Self-describing file.** The checkpoint stores the model type and its configuration *before* the weights. A reader can therefore construct an empty model of the right shape first (`new MiniGPT(config_from(...))`) and then fill in the values. The tokenizer vocabulary is stored too, so the same IDs map to the same characters.
- **Two-pass load.** `read_checkpoint_header` reads only the header and the tokenizer; `load_checkpoint_params` re-opens the file and reads the parameters. This keeps the model factory simple: the right class is created before any weights are read.
- **Strict validation.** Every parameter name and shape is compared with the model's own `parameters()` list. A mismatch (for example a checkpoint from a model with a different `n_embd`) is an error instead of silently loading wrong weights.
- **Portability.** Integers are written byte by byte in little-endian order and weights as float32. A checkpoint written on Windows can be read on Linux or macOS, and by the double-precision test build.

---

## 8.12 Sequence: CI pipeline

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant GH as GitHub
    participant BT as build-test matrix
    participant TR as train job
    participant BM as benchmark job
    participant CV as coverity.yml
    participant CS as scan.coverity.com

    Dev->>GH: push or pull request
    GH->>BT: start 4 runners (ubuntu gcc, ubuntu clang, windows msvc, macos clang)
    BT->>BT: cmake configure, build, ctest (12 tests)
    BT-->>GH: pass or fail, test logs as artifacts
    alt all build-test runners passed
        par
            GH->>TR: start
            TR->>TR: stages 1 to 5 with quality gates
            TR-->>GH: job summary, training-results artifact
        and
            GH->>BM: start
            BM->>BM: nn_bench all threads and 1 thread
            BM-->>GH: job summary, benchmark JSON artifact
        end
    else a runner failed
        GH-->>Dev: CI failed, train and benchmark skipped
    end
    Note over GH,CS: weekly schedule or manual run
    GH->>CV: start
    alt COVERITY_SCAN_TOKEN and EMAIL secrets set
        CV->>CS: download cov-analysis (token)
        CV->>CV: cov-build cmake --build
        CV->>CS: upload cov-int.tgz
        CS-->>Dev: analysis results by e-mail and dashboard
    else secrets missing
        CV-->>GH: summary "not configured", job skipped
    end
```

**How to read it.** `alt` frames are alternatives, `par` frames run in parallel. The Coverity part is a separate workflow with its own trigger.

- **Fail fast, then do expensive work.** The training and benchmark jobs declare `needs: build-test`, so they only start when every platform has built and passed all unit, gradient and training regression tests. The two follow-up jobs then run in parallel.
- **Different purposes.** `build-test` answers "is the code correct on every platform?". `train` answers "does the whole pipeline still learn to the documented quality?". `benchmark` answers "how fast is it?" and records numbers without failing, because shared runners are noisy.
- **Coverity is opt-in and rate-limited.** It runs weekly or on demand, only when the repository secrets exist, and skips cleanly otherwise (chapter 7).

---

## 8.13 Call stack: forward pass of the mini GPT

The diagram below uses activation bars: a bar opens when a function is called and closes when it returns, so the nesting of the bars is the call stack.

```mermaid
sequenceDiagram
    participant main as gpt_train main
    participant gpt as MiniGPT
    participant emb as Embedding
    participant blk as TransformerBlock
    participant ln as LayerNorm
    participant att as CausalSelfAttention
    participant lin as Linear
    participant ops as ops

    main->>+gpt: forward(ids, B, T)
    gpt->>+emb: wte.forward(ids)
    emb-->>-gpt: tok
    gpt->>+emb: wpe.forward(pos)
    emb-->>-gpt: pos
    gpt->>+blk: h0.forward(x)
    blk->>+ln: ln1.forward(x)
    ln-->>-blk: normalized
    blk->>+att: attn.forward(...)
    att->>+lin: qkv.forward(...)
    lin->>+ops: linear_forward(y, x, W, b, N, C, 3C)
    ops-->>-lin: done
    lin-->>-att: qkv B x T x 3C
    att->>att: scores, causal softmax, att v (OpenMP over b, t, h)
    att->>+lin: proj.forward(out)
    lin->>+ops: linear_forward
    ops-->>-lin: done
    lin-->>-att: B x T x C
    att-->>-blk: attention output
    blk->>blk: add residual 1
    blk->>+ln: ln2.forward(h)
    ln-->>-blk: normalized
    blk->>+lin: fc.forward, gelu, fc_proj.forward
    lin->>+ops: linear_forward (twice)
    ops-->>-lin: done
    lin-->>-blk: MLP output
    blk->>blk: add residual 2
    blk-->>-gpt: x
    Note over gpt,blk: h1 .. h(L-1) repeat the same nested calls
    gpt->>+ln: ln_f.forward(x)
    ln-->>-gpt: normalized
    gpt->>+lin: lm_head.forward(x)
    lin->>+ops: linear_forward(N = B*T, C, V)
    ops-->>-lin: done
    lin-->>-gpt: logits
    gpt-->>-main: logits B x T x V
```

**Deepest stack (snapshot while the attention input projection runs):**

```mermaid
flowchart TB
    F0["#0 nn::ops::linear_forward(y, x, W, b, N, C, 3C)<br/>src/ops.cpp - OpenMP loop over rows"]
    F1["#1 nn::Linear::forward(x)<br/>src/layers/linear.cpp - qkv"]
    F2["#2 nn::CausalSelfAttention::forward(x)<br/>src/layers/attention.cpp"]
    F3["#3 nn::TransformerBlock::forward(x)<br/>src/layers/transformer_block.cpp - block h0"]
    F4["#4 nn::MiniGPT::forward(ids, B, T)<br/>src/models/minigpt.cpp"]
    F5["#5 main()<br/>apps/gpt_train.cpp - training step"]
    F0 --- F1 --- F2 --- F3 --- F4 --- F5
```

**How to read it.** In the first diagram, follow the bars: everything between `forward(ids, B, T)` and its returning arrow happens *inside* `MiniGPT::forward`. The second diagram is what a debugger would show at a breakpoint in `ops::linear_forward`, frame `#0` at the top.

- **Depth stays small and fixed.** The deepest stack is only six frames: program → model → block → attention → linear → kernel. Model depth (`n_layer`) does not make the stack deeper, because the blocks are called one after another in a loop, not recursively.
- **Almost all the work is in the leaves.** Embeddings and LayerNorm are cheap; the time goes to `ops::linear_forward` (four calls per block plus `lm_head`) and to the attention loop. These are the only places that are parallelized, which is consistent with the benchmark in chapter 6.
- **Every frame caches its inputs.** `Linear` keeps `x`, `LayerNorm` keeps `xhat` and `rstd`, attention keeps `qkv` and `att`. The backward call stack (8.14) reads these caches instead of recomputing the forward pass.

---

## 8.14 Call stack: backward pass of the mini GPT

```mermaid
sequenceDiagram
    participant main as gpt_train main
    participant ce as SoftmaxCrossEntropy
    participant gpt as MiniGPT
    participant blk as TransformerBlock
    participant att as CausalSelfAttention
    participant lin as Linear
    participant ops as ops
    participant emb as Embedding

    main->>+ce: backward()
    ce-->>-main: dlogits = (p - onehot) / N
    main->>+gpt: backward(dlogits)
    gpt->>+lin: lm_head.backward(dlogits)
    lin->>+ops: linear_backward(dx, dW, db, dy, x, W)
    ops-->>-lin: dW accumulated, dx returned
    lin-->>-gpt: d(ln_f output)
    gpt->>gpt: ln_f.backward
    gpt->>+blk: h(L-1).backward(g)
    blk->>+lin: fc_proj.backward, gelu.backward, fc.backward
    lin->>+ops: linear_backward (twice)
    ops-->>-lin: done
    lin-->>-blk: d(ln2 output)
    blk->>blk: ln2.backward, add gradient highway 2
    blk->>+att: attn.backward(dh)
    att->>+lin: proj.backward(dh)
    lin->>+ops: linear_backward
    ops-->>-lin: done
    lin-->>-att: dout
    att->>att: dv, softmax backward, dq, dk (OpenMP over b, h)
    att->>+lin: qkv.backward(dqkv)
    lin->>+ops: linear_backward
    ops-->>-lin: done
    lin-->>-att: d(ln1 output)
    att-->>-blk: d(ln1 output)
    blk->>blk: ln1.backward, add gradient highway 1
    blk-->>-gpt: g for the block below
    Note over gpt,blk: h(L-2) .. h0 repeat the same nested calls
    gpt->>+emb: wte.backward(g)
    emb-->>-gpt: rows of wte.grad accumulated
    gpt->>+emb: wpe.backward(g)
    emb-->>-gpt: rows of wpe.grad accumulated
    gpt-->>-main: all Parameter::grad filled
```

**How to read it.** This is the exact reverse of 8.13: the last layer of the forward pass (`lm_head`) is the first to run backward, and the embeddings are last.

- **Each frame does two things.** It returns the gradient with respect to its *input* to the caller (the value that travels down the stack), and as a side effect it adds the gradient with respect to its *parameters* into `Parameter::grad`. `linear_backward` shows this most clearly: `dW += dyᵀ x` (side effect) and `dx = dy W` (return value).
- **Highways inside the stack.** After `ln2.backward` and `ln1.backward` the block adds the incoming gradient back (8.6). In the call stack these are plain additions in the `TransformerBlock::backward` frame, not extra calls.
- **The attention frame is the most complex one.** Between its two `Linear` calls it runs the hand-written attention backward (values, softmax, queries and keys, section 4.3). The loop is parallelized over (batch, head) pairs so that no two threads write the same gradient.
- **Why both embeddings get the same gradient.** In the forward pass `x = tok + pos`, and the derivative of a sum with respect to each term is 1. `wte.backward` and `wpe.backward` therefore both receive `g` and scatter it into the rows that were used.

---

## 8.15 Call stack: the classic node/link network learning one pattern

```mermaid
sequenceDiagram
    participant tr as Train (classic_train)
    participant net as Generic_BackProp
    participant hid as BP_Hidden_Node
    participant out as BP_Output_Node
    participant lnk as Epoch_BP_Link

    tr->>+net: Epoch(n) at the start of each epoch
    net->>+lnk: Epoch(n) for every link
    lnk-->>-net: weight += accumulated / n + momentum * delta
    net-->>-tr: done
    tr->>+net: Set_Value(pattern)
    net-->>-tr: input nodes hold the inputs
    tr->>+net: Run()
    loop every hidden and output node, in order
        net->>+hid: Run() = Feed_Forward_Node::Run
        hid->>+lnk: Weighted_In_Value() per input link
        lnk-->>-hid: input value * weight
        hid->>hid: value = Transfer_Function(sum) = sigmoid
        hid-->>-net: done
    end
    net-->>-tr: outputs computed
    tr->>+net: Set_Error(pattern)
    net-->>-tr: output nodes hold the targets
    tr->>+net: Learn()
    loop every node from last to first hidden node
        net->>+out: Learn() = BP_Output_Node::Learn
        out->>out: error = Compute_Error() (virtual)
        Note right of out: output node: value(1-value)(target-value)<br/>hidden node: value(1-value) * sum Weighted_Out_Error
        loop every input link
            out->>+lnk: Update_Weight(lr * error * In_Value())
            lnk-->>-out: change added to the epoch accumulator
        end
        out-->>-net: done
    end
    net-->>-tr: pattern learned
```

**How to read it.** This is one iteration of the inner loop of `Train()` in `apps/classic_train.cpp` (formerly `OScopeThread::Run()` in the MFC application), with the `Epoch_BP_Link` variant that the original application used.[^rumelhart]

- **Granularity.** Every call operates on **one node** or **one link**. For the 4-5-3 iris network, one pattern means 8 node `Run()` calls, 35 link reads, 8 `Learn()` calls and 35 `Update_Weight()` calls, each through virtual dispatch and linked-list traversal. Compare 8.13, where one call to `linear_forward` handles a whole layer for a whole batch.
- **Virtual dispatch implements the two δ formulas.** `BP_Hidden_Node` inherits `Learn()` from `BP_Output_Node` and only overrides `Compute_Error()`. The same `Learn()` therefore applies the output formula `(t−a)a(1−a)` or the hidden formula `a(1−a)·Σ w·δ`, depending on the node's class (chapter 1.5).
- **Order matters.** `Learn()` walks the nodes from the last to the first hidden node. Each hidden node reads the errors of the nodes above it (`Weighted_Out_Error`), which must already have been computed. This hand-written reverse order is exactly what `Sequential::backward` and `MiniGPT::backward` do with reverse iterators.
- **Epoch accumulation.** With `Epoch_BP_Link`, `Update_Weight` only *accumulates* the change. The weights change once per epoch, in `Epoch(n)`, using the average change plus momentum. This is the full-batch gradient descent that `mlp_train` reproduces with `--batch 0`.

---

## 8.16 Sequence: generation with a KV cache

```mermaid
sequenceDiagram
    autonumber
    participant G as generate()
    participant M as MiniGPT
    participant B as TransformerBlock x L
    participant A as CausalSelfAttention
    participant KV as k_cache, v_cache (per layer)

    G->>M: begin_generation(prompt, P tokens)
    M->>M: reset_cache, embed tokens at positions 0 .. P-1
    loop every block
        M->>B: forward_cached(x: 1 x P x C)
        B->>A: forward_cached(ln1(x))
        A->>KV: append P rows of k and v
        A->>A: each new position attends to cache rows up to itself
        A-->>B: attention output
        B-->>M: x (MLP applied to the P positions)
    end
    M-->>G: logits of position P-1
    G->>G: sample token
    loop every further token while the cache is not full
        G->>M: continue_generation(token)
        M->>M: embed 1 token at position = cache length
        loop every block
            M->>B: forward_cached(x: 1 x 1 x C)
            B->>A: forward_cached
            A->>KV: append 1 row of k and v
            A->>A: one query against all cached rows
            A-->>B: output for 1 position
            B-->>M: x for 1 position
        end
        M-->>G: logits
        G->>G: sample token
    end
    Note over M,KV: cache full (block_size rows)
    G->>M: continue_generation(token)
    M->>M: keep last block_size/2 tokens, reset_cache, prefill them
    M-->>G: logits, generation continues incrementally
```

**How to read it.** Messages 1–9 are the *prefill*: the whole prompt goes through the model once, exactly as in training, but every attention layer also stores the keys and values of the prompt positions. After that, every token needs one call per block that processes **a single position** (messages 11–20). Compare this with 8.13, where every new token re-runs all positions.

- **What is cached and what is not.** Only attention looks at other positions, so only its keys and values need to be kept. LayerNorm, the projections, the MLP and the output head are position-wise and run for the new position only.
- **Exactness.** The cached attention uses the same arithmetic in the same order as the full forward pass, so the logits are bit-identical while the context fits in the window (`TestKVCache`).
- **The full-window case** (the last frame) is the one place where the cached path differs from the recompute path: absolute positions are baked into the cached keys, so the cache is rebuilt from the most recent half window (section 4.10).
- **Speed.** For a 64-token window the benchmark measures about 24× more tokens per second with the cache (chapter 6.8).

---

## 8.17 Flow: interrupting and resuming training

```mermaid
flowchart TD
    subgraph RUN1["Session 1: gpt_train --state run.state --stop-after 60"]
        direction TB
        A1["steps 0 .. 59: train"] --> E1["step 60: evaluate, maybe save best checkpoint"]
        E1 --> S1["save_train_state:<br/>weights (exact), AdamW m, v, t,<br/>RNG state, step 60, best val"]
        S1 --> X1(["stop"])
    end
    subgraph RUN2["Session 2: gpt_train --state run.state --resume"]
        direction TB
        L2["load_train_state into a freshly built<br/>model, optimizer and RNG"] --> K2["skip the evaluation at step 60<br/>(already logged), append to the CSV log"]
        K2 --> A2["steps 60 .. 119: train<br/>same batches, same updates"]
        A2 --> E2["step 120: evaluate, checksum"]
    end
    subgraph REF["Reference: one uninterrupted run"]
        direction TB
        R1["steps 0 .. 119: train"] --> R2["step 120: evaluate, checksum"]
    end
    X1 -. "run.state" .-> L2
    E2 -. "equal checksum and best val loss" .- R2
```

**How to read it.** The two upper boxes are two separate processes. Together they must produce exactly what the single process at the bottom produces. The dashed link at the bottom is what the ctest `gpt_resume_bit_identical` checks.

- **What makes the continuation exact.** The training loop depends on four things that change over time: the weights, the optimizer state, the random number generator that draws the training batches, and the step counter, which drives the learning-rate schedule and evaluation. All four are saved without loss. The weights and AdamW moments are stored in the build's native precision, and the RNG as the standard textual `mt19937_64` state. Nothing else (data, tokenizer, model shape) changes between sessions.
- **Where the state is taken.** State is saved right after an evaluation and before the next batch is drawn. The resumed run therefore starts by drawing exactly the batch that the uninterrupted run drew next. It also skips the evaluation that was already logged, so the CSV log has no duplicate line.
- **Safety.** The state file is written to a temporary file and renamed, so a crash while saving never destroys the previous state. Loading checks the format version, the precision, the optimizer kind and every parameter name and shape.

---

## 8.18 Flow: BPE training and encoding

```mermaid
flowchart TD
    subgraph TRAIN["BpeTokenizer::train(text, vocab_size)"]
        direction TB
        T0["seq = character ids of the text<br/>vocabulary = characters (ids 0 .. B-1)"] --> T1{"vocabulary smaller<br/>than vocab_size?"}
        T1 -- no --> T5(["merges table, pieces"])
        T1 -- yes --> T2["count every adjacent pair (a, b) in seq"]
        T2 --> T3{"best pair occurs<br/>at least twice?"}
        T3 -- no --> T5
        T3 -- yes --> T4["record merge (a, b) -> new id<br/>replace every a b in seq by the new id<br/>piece(new) = piece(a) + piece(b)"]
        T4 --> T1
    end
    subgraph ENC["encode(text)"]
        direction TB
        E0["character ids of the text<br/>(unknown characters skipped)"] --> E1["apply merge 0, merge 1, ...<br/>in training order"]
        E1 --> E2(["token ids"])
    end
    subgraph DEC["decode(ids)"]
        direction TB
        D0["concatenate piece(id) for every id"] --> D1(["text, identical to the input"])
    end
    T5 --> E1
    E2 --> D0
```

**How to read it.** Training (top) runs once, on the training text, and produces the merge table. Encoding (middle) and decoding (bottom) use that table for any text.

- **Greedy and deterministic.** Each iteration merges the single most frequent pair. Ties are broken by the smallest ids, so the same text always gives the same tokenizer (`TestBpe` trains twice and compares).
- **Why applying the merges in order reproduces training.** Training replaced pairs in exactly this order on the training text, so replaying the same sequence of replacements on the same text produces the same token sequence. On a new text the same rules apply, and frequent fragments become single tokens.
- **Lossless.** Every token is the concatenation of two earlier tokens, down to single characters, so decoding just concatenates the pieces and restores the text exactly.
- **What changes for the model.** The vocabulary grows from about 65 characters to 512 tokens on tiny-shakespeare, and a 128-token context covers more than twice as many characters (chapter 6.9).

---

## 8.19 Sequence: batched generation

```mermaid
sequenceDiagram
    autonumber
    participant G as generate_batch()
    participant M as MiniGPT
    participant C as KVCache per sequence
    participant B as TransformerBlock x L

    G->>M: begin_generation_batch(prompts)
    M->>M: pack all prompt positions as one matrix (sum of prompt lengths x C)
    M->>B: forward_cached_packed: projections for all rows at once, row t of prompt i attends to cache i up to t
    B->>C: fill cache i with the keys and values of prompt i
    M->>M: ln_f and head on the last row of each prompt only
    M-->>G: logits for every sequence
    G->>G: draw random numbers for sequences 0, 1, ..., N-1 in order, then sample them in parallel
    loop every further step
        G->>M: continue_generation_batch(last tokens)
        M->>C: full cache? RoPE: drop oldest row. Learned positions: rebuild
        M->>M: embed N new tokens as one N x C matrix
        loop every block
            M->>B: forward_cached_packed(x: N x C, one row per sequence)
            B->>B: LayerNorm, qkv projection for all N rows at once
            B->>C: append k, v of row i to cache i
            B->>B: attention of row i against cache i (per sequence)
            B->>B: output projection and MLP for all N rows at once
            B-->>M: x (N x 1 x C)
        end
        M-->>G: N rows of logits
        G->>G: draw random numbers in order, sample the N sequences in parallel
    end
```

**How to read it.** Compare this with 8.16, which shows the same steps for one sequence. The difference is in messages 10–17: every matrix operation that works position by position now processes one row per sequence **in a single call**. Only the attention (message 14) is done sequence by sequence, because each sequence attends to its own cache.

- **Why it is faster.** For one sequence, each projection is a matrix-vector product, which is limited by reading the weight matrix from memory. For N sequences, the same weight matrix is read once and used N times (a matrix-matrix product), so the cost per token drops (chapter 6.9).
- **Different prompt lengths** need no padding (messages 2–5): the positions of all prompts are packed one after another, and each row attends only to the rows of its own prompt. Only the last row of each prompt goes through `ln_f` and the head. The steps use the same packed call with one row per sequence.
- **Same result as one by one.** Each row goes through exactly the same arithmetic as in single-sequence generation, and the random numbers are drawn in a fixed order from one RNG; the sampling itself then runs on parallel threads, which gives the same tokens (chapter 6.35, `TestSamplingFastPaths`). With greedy decoding the output equals separate `generate()` calls (`TestBatchGeneration`).

---

## 8.20 Flow: where the model options act

```mermaid
flowchart TB
    IDS["token ids"] --> WTE["wte: token embedding"]
    WTE --> SUM(("+"))
    WPE["wpe: learned positions<br/>(absent with --rope)"] --> SUM
    SUM --> D0["Dropout<br/>(--dropout p, training only)"]
    D0 --> BLK
    subgraph BLK["TransformerBlock x L"]
        direction TB
        L1["ln1"] --> QKV["qkv projection"]
        QKV --> ROT["rotate q and k by position<br/>(--rope)"]
        ROT --> ATT["softmax(q k^T / sqrt(hs))"]
        ATT --> DA["Dropout on attention weights"]
        DA --> AV["weighted sum of v, proj"]
        AV --> D1["Dropout"] --> R1(("+ residual"))
        R1 --> L2["ln2 -> fc -> GELU -> fc_proj"] --> D2["Dropout"] --> R2(("+ residual"))
    end
    BLK --> LNF["ln_f"]
    LNF --> HEAD["output head:<br/>lm_head, or wte transposed (--tie-weights)"]
    WTE -. "shared matrix with --tie-weights" .- HEAD
    HEAD --> LOG(["logits"])
```

**How to read it.** This is the model of 8.5 with every optional component drawn in. Boxes labelled with an option are only active when that option is given. With all options off, the model is exactly the default GPT of chapter 4.

- **Dropout** (4 places) is active only in training mode and draws its masks from the training RNG. Evaluation, checkpoint loading and generation switch it off.
- **RoPE** replaces the `wpe` table by a rotation of q and k inside every attention layer. Position then enters only through the relative angle between a query and a key.
- **Weight tying** connects the first and the last box: the same matrix maps tokens to vectors and vectors back to token scores, and its gradient is the sum of both uses.

## 8.21 CUDA backend architecture

```mermaid
flowchart TB
    subgraph APP["Programs (apps/, tests/)"]
        TRAIN["gpt_train, charlm_train, mlp_train,<br/>nn_bench, test_cuda"]
    end

    subgraph LAYERS["Layers and training code (src/layers, src/models, src/optim.cpp)"]
        direction LR
        LIN["Linear<br/>forward / backward"]
        HEAD["MiniGPT tied head<br/>head_forward / head_backward"]
        GELU["GELU"]
        LN["LayerNorm"]
        OPT["AdamW::step<br/>clip_grad_norm"]
        ATT["CausalSelfAttention core (step 3)<br/>RoPE, scores, softmax, att v"]
        S3["Embedding, Dropout,<br/>SoftmaxCrossEntropy (step 3)"]
        CPUONLY["CPU only:<br/>KV-cache generation, SGD,<br/>MSELoss, classic network"]
    end

    subgraph TENSOR["nn::Tensor (include/nn/tensor.h, src/tensor.cpp)"]
        direction LR
        HOSTC["host copy<br/>std::vector&lt;real&gt; data_"]
        STATE{{"state_<br/>Host / Device / Both"}}
        DEVC["device copy<br/>void* dev_"]
        HOSTC --- STATE --- DEVC
    end

    subgraph DEV["Device layer (internal, built only with NN_USE_CUDA)"]
        DOPS["dev:: (src/device_ops.cpp)<br/>prefer(), linear_forward / backward,<br/>embedding, softmax_ce (uploads ids / targets)"]
        KER["cudak:: (src/cuda_kernels.cu, nvcc)<br/>fill, add, scale, sum_squares, bias_add,<br/>col_sum_add, gelu, layernorm, adamw,<br/>dropout, embedding, softmax_ce, rope, attention"]
        CDET["ops::cuda_detail (src/ops_cuda.cpp)<br/>Context + cuBLAS handle, gemm_device,<br/>Pool allocator, copy_to_device / to_host"]
        STEP1["step 1 path: ops::linear_forward /<br/>linear_backward on host pointers"]
    end

    subgraph RT["NVIDIA libraries"]
        CUBLAS["cuBLAS<br/>cublasSgemm / cublasDgemm"]
        CUDART["CUDA runtime<br/>cudaMalloc, cudaMemcpy, kernel launch"]
    end
    GPU[("GPU memory and SMs")]

    TRAIN --> LAYERS
    LIN --> DOPS
    HEAD --> DOPS
    GELU --> KER
    LN --> KER
    OPT --> KER
    ATT --> KER
    S3 --> DOPS
    S3 --> KER
    DOPS --> CDET
    DOPS --> KER
    CPUONLY -- "data(): download if needed" --> TENSOR
    LAYERS -- "device_read / device_write / device_out" --> TENSOR
    TENSOR -- "device_alloc / device_free,<br/>copies" --> CDET
    STEP1 --> CDET
    CDET --> CUBLAS
    CDET --> CUDART
    KER --> CUDART
    CUBLAS --> GPU
    CUDART --> GPU
```

**How to read it.** Arrows point from the caller to the code it calls. The top two layers are the code that already existed before the CUDA backend. The `Device layer` and the `NVIDIA libraries` are added only by `-DNN_USE_CUDA=ON`. `nn::Tensor` sits between them: every value that moves between the CPU and the GPU goes through it.

- **`nn::Tensor` owns both copies.** A tensor keeps its values in a host `std::vector` (`data_`), in a block of GPU memory (`dev_`), or in both. `state_` records which copies are current: `Host`, `Device` or `Both`. The class has the same members in every build. A CPU-only build never sets `Device`, so its tensors behave exactly as before. Because the layout never changes, the public header does not depend on the build option, while `NN_USE_CUDA` stays a private definition of the library.
- **Two ways to reach the values.** CPU code keeps using `data()`, `operator[]` and `at()`, and gets a current host copy (8.22). GPU code asks for a device pointer: `device_read()` for an input, `device_write()` for a value it updates in place (a gradient that is accumulated, an AdamW parameter), and `device_out()` for an output it overwrites completely (no upload).
- **`dev::` decides and calls cuBLAS.** `src/device_ops.cpp` holds the placement rule `dev::prefer()` and the tensor-level linear layer. The plain `Linear` and the weight-tied output head of `MiniGPT` both call it, so both run their three matrix products (`y`, `dW`, `dx`) through `cuda_detail::gemm_device` without host copies.
- **`cudak::` kernels.** `src/cuda_kernels.cu` is the only file compiled by nvcc. Each kernel implements the same formula as the CPU loop it replaces, in the same precision (`real` is float in `nn` and double in `nn_f64`). Kernels are launched on the default stream, so they run in call order without explicit synchronization.
- **`ops::cuda_detail`** (`src/ops_cuda.cpp`) owns the global resources: the cuBLAS handle in `Context`, the caching allocator `Pool`, and the copy functions. These are plain C++ against the CUDA runtime API. Step 1's host-pointer path (`ops::linear_forward` / `linear_backward`) is still there for callers that pass raw pointers, for example the kernel comparisons in `test_cuda`.
- **Step 3 moved the rest of a training step to the GPU.** The attention core (RoPE, scores, causal softmax, attention dropout, weighted sum and their backward pass), the embedding lookup and its accumulating backward pass, dropout and the softmax cross-entropy now have kernels too. `dev::` uploads the token ids and targets (plain `int` arrays, not tensors) and downloads the per-row losses; nothing else crosses the bus during a step.
- **The CPU-only box** is what is left: generation with the KV cache (its caches are host vectors), `SGD`, `MSELoss` and the classic network. Reading their inputs with `data()` downloads them from the GPU when needed, so the results stay correct.

---

## 8.22 Flow: where an operation runs, and the state of a tensor

```mermaid
flowchart TB
    START(["layer forward / backward,<br/>or AdamW / clip_grad_norm per parameter"]) --> EN{"CUDA build and<br/>ops::cuda_enabled()?<br/>(GPU present, NN_CUDA != 0)"}
    EN -- no --> CPU["CPU loop on data()<br/>(OpenMP above 65536 elements)"]
    EN -- yes --> DO{"input already only on the GPU?<br/>dev::device_only(x)"}
    DO -- yes --> GPU["GPU: cuBLAS / cudak kernel<br/>result = Tensor::device(shape)"]
    DO -- no --> WK{"work >= NN_CUDA_MIN_WORK (2^22)?<br/>Linear: N*I*O, attention: B*NH*T*T*hs<br/>GELU, LayerNorm, Dropout, Embedding,<br/>softmax CE: 64 * elements"}
    WK -- yes --> UP["device_read() uploads the input<br/>(it then has state Both)"] --> GPU
    WK -- no --> CPU
    GPU --> OUT(["output tensor has state Device:<br/>the next layer finds it on the GPU"])
    CPU --> OUTH(["output tensor has state Host"])
```

```mermaid
stateDiagram-v2
    [*] --> Host: Tensor(shape)
    [*] --> Device: Tensor::device(shape)
    Host --> Both: device_read()<br/>upload
    Host --> Device: device_write() upload,<br/>device_out() no upload
    Both --> Host: data(), operator[] (non-const)<br/>device copy stale
    Both --> Device: device_write(), device_out()<br/>host copy stale
    Both --> Both: data() const, device_read()
    Device --> Both: data() const, operator[] const<br/>download (sync_host)
    Device --> Host: data() non-const<br/>download, device copy stale
    Device --> Device: device_read(), device_write(),<br/>fill / add_ on the GPU
```

**How to read it.** The first diagram is the decision every GPU-capable operation makes. The second is the life of one tensor: the boxes are the values of `Tensor::state_`, and the labels on the arrows are the member functions that cause each transition.

- **"Follow the data".** An operation moves to the GPU if its input is already there, whatever its size. This keeps a chain of GPU operations on the GPU: `ln2 → fc → GELU → fc_proj` runs entirely in GPU memory once `ln2`'s input has been uploaded. Without this rule, a small GELU between two large matrix products would download its input and upload its output again.
- **The size threshold starts a chain.** When the input is on the host, the operation only moves to the GPU if it is large enough to pay for the upload. The threshold is the one from step 1, `NN_CUDA_MIN_WORK = 2^22` multiply-adds. Element-wise and per-row operations count 64 units per element, so they qualify from 65,536 elements, the same size from which the CPU loops start OpenMP. With `NN_CUDA_MIN_WORK=0` every supported operation runs on the GPU. `test_cuda` uses that setting.
- **Backward follows its forward pass.** `LayerNorm::backward`, `CausalSelfAttention::backward`, `Dropout::backward` and `SoftmaxCrossEntropy::backward` use the GPU exactly when their forward pass did, because what they cached (`xhat`, the attention weights, the dropout seed, the probabilities) then exists only on the GPU. `Linear::backward`, `GELU::backward` and `Embedding::backward` also go to the GPU when their cached input or gradient lives only there.
- **Cheap checks first.** `dev::enabled()` initializes CUDA on its first call (about 130 ms). Every placement test therefore checks `device_only()` and the work size first and asks `enabled()` last, so a small model that never qualifies (the iris MLP) never pays for the initialization.
- **Lazy, one-directional copies.** Nothing is copied when a value changes. A copy happens only when the other side asks for the value and its copy is stale. A **const** read (`data() const`, `operator[] const`) downloads and leaves both copies valid (`Both`). A **non-const** access returns a writable host pointer, so the device copy must be considered stale (`Host`). That is why CPU code that only reads should use a const reference: it keeps the device copy usable for the next GPU operation.
- **Thread safety.** CPU loops access tensors from several OpenMP threads. The state is an atomic, and the slow path (`sync_host`, `make_host_only`) takes a mutex and re-checks the state, so only the first thread copies and the others then see `Both`.
- **Memory is reused, not freed.** When a tensor that has a device block is destroyed, the block goes back to `cuda_detail::Pool` and is kept, keyed by its size rounded up to 256 bytes. A training step allocates the same activation sizes every time, so from the second step on almost every `device_alloc` is served from the pool without calling `cudaMalloc`. If `cudaMalloc` fails, the cached blocks are released and the allocation is retried once.

---

## 8.23 Sequence: one GPT training step with the CUDA backend

```mermaid
sequenceDiagram
    autonumber
    participant App as gpt_train
    participant M as MiniGPT
    participant D as dev:: (ids, targets, loss)
    participant L as GPU layers<br/>(ln, Linear, GELU, Dropout)
    participant A as attention core
    participant G as GPU (cuBLAS + cudak)
    participant O as AdamW / clip_grad_norm

    App->>O: zero_grad()
    O->>G: cudak::fill(grad, 0) for every gradient
    App->>M: forward(ids, B, T)
    M->>D: wte (+ wpe) embedding_forward
    D->>G: upload B*T ids, gather rows of the table
    M->>L: drop_emb (seed from the training Rng)
    loop each block h0 .. h(L-1)
        M->>L: ln1.forward(x), qkv: gemm_device + bias_add
        L-->>A: qkv_out_ (state Device)
        A->>G: rope, attention_forward (one block per query row)
        A->>L: proj.forward(out), drop_attn, residual add_
        M->>L: ln2, fc, GELU, fc_proj, drop_mlp, residual add_
    end
    M->>L: ln_f, head (lm_head or tied wte)
    M-->>App: logits (Device)
    App->>D: SoftmaxCrossEntropy::forward
    D->>G: upload targets, softmax_ce_forward
    G-->>D: N per-row losses (doubles), summed on the host
    App->>M: backward(ce.backward()) (dlogits on the GPU)
    M->>L: head, ln_f backward: dW += on the GPU
    loop each block h(L-1) .. h0
        M->>L: drop_mlp, fc_proj, GELU, fc, ln2 backward
        M->>L: drop_attn, proj.backward
        L-->>A: dout (Device)
        A->>G: attention_backward (dq per query row, dk / dv per key row), rope inverse
        A->>L: qkv.backward(dqkv), ln1.backward, residual add_
    end
    M->>D: drop_emb backward, wte / wpe embedding_backward
    D->>G: upload ids, add rows into wte.grad in order
    App->>O: clip_grad_norm(params, 1.0)
    O->>G: cudak::sum_squares per gradient (one double to the host each)
    O->>G: cudak::scale if the norm is too large
    App->>O: step()
    O->>G: cudak::adamw(value, grad, m, v) for every parameter
```

**How to read it.** This is the step of 8.10 with the CPU/GPU boundary drawn in. `G` is the GPU, and every arrow between `D` and `G` is a copy between host and device memory. The numbers give the order; the `loop` frames repeat for every block.

- **Everything stays on the GPU between steps.** Every parameter (the embedding tables included), every gradient and the AdamW moments `m` and `v` are uploaded once, in the first step. From then on they are never copied back unless a program reads them (evaluation, saving a checkpoint).
- **What crosses the bus in a step.**
  - Up: the `B·T` token ids (once for `wte`, once for `wpe` without RoPE, again for the backward pass) and the `B·T` targets (forward and backward), all `int` arrays.
  - Down: `B·T` per-row losses as `double`, and one `double` per parameter tensor for the gradient norm.
  - No tensor: `test_cuda` checks with `ops::cuda_tensor_downloads()` and `cuda_tensor_uploads()` that steps 2 to 5 of a training run copy no tensor at all.
- **Attention runs as two kinds of blocks.** The forward kernel and the first backward kernel use one block per query row `(b, h, t)`: the row of scores and weights sits in shared memory, and `dq` is summed over the keys `t2 ≤ t`. The second backward kernel uses one block per key row `(b, h, t2)` and sums `dk` and `dv` over the queries `t ≥ t2` in increasing order. Each output element is written by exactly one thread, so no atomics are needed and the result is the same on every run.
- **Dropout needs no mask in memory.** A dropout layer draws one 64-bit seed from the training generator and the kernel keeps element *i* when a hash of (seed, *i*) is below 1 − p. The backward pass recomputes the same mask from the seed. Attention dropout does the same for the `[B, NH, T, T]` weights inside the attention kernels.
- **Gradient clipping needs one value per parameter on the host.** The global norm is a sum over all parameters. Each gradient contributes one `double` computed by `cudak::sum_squares` with a fixed number of blocks, so the norm is reproducible from run to run.
- **Order and synchronization.** All kernels and cuBLAS calls go to the default CUDA stream, so they execute in call order. A host copy (`cudaMemcpy`) waits for the GPU work before it. Downloading the losses is therefore the one point per step where the CPU waits for the GPU.

---

## 8.24 Call stacks: a GPU matrix product and a download on demand

**Linear layer on the GPU (snapshot while `fc` computes its output):**

```mermaid
flowchart TB
    G0["#0 cublasSgemm(handle, T, N, O, N, I, ...)<br/>cuBLAS - column-major y^T = W x^T"]
    G1["#1 nn::ops::cuda_detail::gemm_device(ta, tb, m, n, k, A, lda, B, ldb, C, ldc, accumulate)<br/>src/ops_cuda.cpp - takes the Context mutex"]
    G2["#2 nn::dev::linear_forward(x, W, b, O)<br/>src/device_ops.cpp - then cudak::bias_add"]
    G3["#3 nn::Linear::forward(x)<br/>src/layers/linear.cpp - dev::prefer(x, N*I*O) is true"]
    G4["#4 nn::TransformerBlock::forward(x)<br/>src/layers/transformer_block.cpp - fc"]
    G5["#5 nn::MiniGPT::forward(ids, B, T)<br/>src/models/minigpt.cpp"]
    G6["#6 main()<br/>apps/gpt_train.cpp"]
    G0 --- G1 --- G2 --- G3 --- G4 --- G5 --- G6
```

**Download on demand (snapshot while generation without the KV cache reads the last row of the logits):**

```mermaid
flowchart TB
    D0["#0 cudaMemcpy(dst, dev_, bytes, cudaMemcpyDeviceToHost)<br/>CUDA runtime - waits for the queued kernels"]
    D1["#1 nn::ops::cuda_detail::copy_to_host(dst, src, bytes)<br/>src/ops_cuda.cpp"]
    D2["#2 nn::Tensor::make_host_only()<br/>src/tensor.cpp - under the sync mutex, state Device to Host"]
    D3["#3 nn::Tensor::data()  (inline host_writable)<br/>include/nn/tensor.h"]
    D4["#4 nn::MiniGPT::next_token_logits(context)<br/>src/models/minigpt.cpp - logits.data() for the row of the last position"]
    D5["#5 nn::generate(model, prompt, ...)<br/>src/models/language_model.cpp - --no-kv-cache"]
    D6["#6 main()<br/>apps/lm_generate.cpp"]
    D0 --- D1 --- D2 --- D3 --- D4 --- D5 --- D6
```

**Kernel launch (snapshot while `AdamW::step` updates a weight matrix):**

```mermaid
flowchart TB
    K0["#0 k_adamw&lt;&lt;&lt;blocks, 256&gt;&gt;&gt;(p, g, m, v, n, ...)<br/>src/cuda_kernels.cu - grid-stride loop, runs asynchronously"]
    K1["#1 nn::cudak::adamw(...)<br/>src/cuda_kernels.cu - launch, then check_launch()"]
    K2["#2 nn::AdamW::step()<br/>src/optim.cpp - grad or value lives on the GPU"]
    K3["#3 main()<br/>apps/gpt_train.cpp - optimizer step"]
    K0 --- K1 --- K2 --- K3
```

**How to read it.** As in 8.13, frame `#0` is the innermost function, the one a debugger would stop in. The frames are what a debugger shows on the CPU thread. The GPU itself has no call stack: a kernel launch (`<<<...>>>`) or a cuBLAS call only queues the work and returns.

- **Compared with 8.13, the GPU path is one frame deeper** (`dev::linear_forward` between the layer and the GEMM) and ends in cuBLAS instead of the OpenMP loop in `ops::linear_forward`. The layer code decides the placement. Everything below it only executes.
- **A download appears inside ordinary CPU code.** The second stack has no CUDA call in the model code itself: `next_token_logits` just calls `logits.data()` as before. The inline check in `Tensor::data()` finds the state `Device` and takes the slow path. This is how all CPU code of the project works unchanged with GPU-resident tensors, and why a profiler shows these copies under the CPU code that reads them. Before step 3 the same stack appeared inside `CausalSelfAttention::forward` on every block of every training step; now it only appears where a program really needs host values.
- **Where errors surface.** A kernel launch is checked right away by `check_launch` (`cudaGetLastError`). An error inside a running kernel is reported by the next synchronizing call, usually the next `cudaMemcpy` in frames like `#0` of the second stack. In both cases the function throws `std::runtime_error` with the CUDA error text. Unlike step 1, step 2 has no silent fallback to the CPU, because a GPU-resident tensor may have no valid host copy to fall back to.

---

## 8.25 Flow: one cell of Y is one neuron on one sample

```mermaid
flowchart LR
    subgraph C1["Chapter 1: a loop over samples and neurons"]
        direction TB
        L1["for each sample n"] --> L2["for each neuron o"]
        L2 --> L3["z = Σᵢ w_oi · x_ni<br/>(walk the input links of neuron o)"]
        L3 --> L4["a = f(z + b_o)"]
        L4 -- "next o, then next n" --> L2
    end
    subgraph C2["Chapter 2: one product"]
        direction TB
        M1["row n of X<br/>(sample n)"] --> M3["dot product"]
        M2["row o of W = column o of Wᵀ<br/>(the links of neuron o)"] --> M3
        M3 --> M4["Y[n, o]"]
        M4 --> M5["A = f(Y + 1bᵀ)<br/>all N × O cells in one call"]
    end
    L3 -. "same sum,<br/>same numbers" .-> M3
```

**How to read it.** Both sides compute the same $N \times O$ numbers; section 2.2.1 gives the proof and an animated figure.

- **Left (chapter 1)**: two nested loops visit each (sample, neuron) pair in turn, and the inner step is the weighted sum over the input links of one neuron.
- **Right (chapter 2)**: the same pair is one cell of $Y = XW^\top$, the dot product of row $n$ of $X$ with row $o$ of $W$. Because neurons in a layer do not depend on each other, and samples do not either while $W$ is fixed, the loops can be dropped: `ops::linear_forward` computes every cell in one call. Bias and activation act cell by cell.
- **What changes is only the order of work**: the dotted arrow links two computations with identical terms. Floating-point sums in a different order can still differ in the last bits.

---

## 8.26 Flow: chat fine-tuning and answering

```mermaid
flowchart TD
    J["JSON Lines<br/>read_chat_jsonl()"] --> R["render_chat()<br/>&lt;|user|&gt; request &lt;|assistant|&gt; answer &lt;|end|&gt;<br/>ids + is_answer"]
    subgraph TRAIN["Training: gpt_train --chat"]
        direction TB
        R --> D["ChatDataset row: x = ids[0..T), padded with &lt;|end|&gt;<br/>y = next token where it is an answer token,<br/>kIgnore (-1) elsewhere"]
        D --> F["MiniGPT::forward(x, B, T)<br/>logits [B·T, V+3]"]
        F --> L["SoftmaxCrossEntropy<br/>average over kept targets |A|;<br/>ignored rows: gradient 0"]
        L --> BW["MiniGPT::backward, clip, AdamW"]
    end
    subgraph USE["Answering: lm_chat, evaluate_exact_match"]
        direction TB
        H["history + new request"] --> P["chat_prompt(): rendered history<br/>followed by &lt;|assistant|&gt;"]
        P --> G["generate / generate_batch<br/>stop_tokens = {&lt;|end|&gt;}"]
        G --> A(["answer text, &lt;|end|&gt; removed"])
        A --> X{"--eval: equal to<br/>the reference?"}
    end
    BW -. "best checkpoint<br/>(chat tokenizer inside)" .-> G
    R -. "same rendering" .-> P
```

**How to read it.** The same rendering feeds both paths (section 4.19): training on the left side of the dotted arrows, answering after them.

- **Training (top).** One conversation is one row that starts at position 0, as at chat time. Every position still runs through the whole model, but only targets inside an answer (its text and the closing `<|end|>`) reach the loss; the request is context, not a target. Padding is ignored the same way.
- **Answering (bottom).** The prompt ends with `<|assistant|>`, the token after which the model has only ever seen answers. Generation stops at the first `<|end|>`, which the model learned to write because it was a training target.
- **Exact match.** `evaluate_exact_match` answers greedily and compares strings; `gpt_train --chat` runs it on the validation set, `lm_chat --eval` on any file.

## 8.27 Flow: DPO preference tuning

```mermaid
flowchart TD
    SFT["SFT checkpoint<br/>(gpt_train --chat)"] --> EV["lm_chat --eval FILE --pairs-out P<br/>greedy answer to every request"]
    EV --> PR["pairs where answer differs from reference:<br/>chosen = reference, rejected = answer"]
    PR --> DS["two ChatDatasets in pair order<br/>prompt + chosen / prompt + rejected"]
    SFT --> REF["once, before step 1: model in eval mode<br/>s_ref = sequence_logprobs of every pair"]
    DS --> REF
    subgraph STEP["one dpo_train step (P pairs)"]
        direction TB
        B["batch: P chosen rows, then P rejected rows<br/>targets kIgnore outside the answers"] --> F["MiniGPT::forward(x, 2P, T)<br/>logits [2P·T, V]"]
        F --> S["s_θ per sequence; z = β((s_c − r_c) − (s_r − r_r))<br/>L = mean log(1 + e^(−z))"]
        S --> G["row gradient: ∓β·σ(−z)/P × (p − onehot)<br/>chosen rows −, rejected rows +"]
        G --> W{"--sft-weight α > 0?"}
        W -- yes --> C["+ α × cross-entropy gradient<br/>of the chosen rows"]
        W -- no --> BW
        C --> BW["MiniGPT::backward, clip, AdamW"]
    end
    DS --> B
    REF --> S
    BW --> VAL["every --eval-every steps: validation DPO loss,<br/>accuracy, margin, change of s_chosen and s_rejected;<br/>best checkpoint saved"]
```

**How to read it.** The SFT checkpoint plays two roles (section 4.20): it is the starting point of the trained weights and, frozen, the reference model. Only the reference's log-probabilities are needed, and they are computed once, so the step itself holds one model.

- **Pairs (top).** The model answers requests whose reference answers are known. Each wrong answer becomes a rejected answer next to the reference. The pairs therefore show the model its own typical mistakes.
- **The step.** Chosen and rejected rows go through the model as one batch. The DPO weight σ(−z) is large for pairs the model still orders wrongly and small for the rest. Rows in which the two answers agree get gradients that cancel.
- **Diagnostics.** A rising margin means the objective is working. A falling `chosen` means the model makes both answers less likely; `--sft-weight` counters that (chapter 6.27).

---

## 8.28 Flow: the cache-blocked matrix multiplication on the CPU

```mermaid
flowchart TD
    L["ops::linear_forward / linear_backward<br/>XWᵀ, GW, GᵀX as C += A·B with strides"] --> R{"rows M < 16?"}
    R -- "yes (decoding)" --> FR["few_rows: B read in place,<br/>8 columns at a time; tasks of 64 columns"]
    R -- no --> JC["for each slice of N (4096 columns)"]
    JC --> PC["for each K slice of 256, in order"]
    PC --> PB["pack B: K_c × NR panels<br/>(all threads, then a barrier)"]
    PB --> T["parallel over tasks: M_c × N_t tiles of C<br/>(N_t ≤ 256, narrower when M is small)"]
    subgraph TASK["one task (one thread)"]
        direction TB
        PA["pack A: M_c × K_c block into MR-row panels<br/>(96 × 256 floats, in L2)"] --> JR["for each B panel (16 KB, in L1)"]
        JR --> IR["for each A panel"]
        IR --> MK["micro-kernel: MR × NR tile of C in registers<br/>AVX2: 6 × 16, 12 accumulators, FMA<br/>portable: 4 × 8"]
    end
    T --> PA
    MK --> PC
    FR --> OUT["each element of C: c ← c + a_p·b_p for p = 0 … K−1<br/>same order on both paths, any thread count"]
    MK --> OUT
```

**How to read it.** The loops are those of Goto and van de Geijn and of BLIS (chapter 2.8). From the top down, each level keeps a smaller block in a faster memory: a K slice of B in the L2/L3 cache shared by the threads, a block of A in each core's L2, a panel of B in L1, and a tile of C in registers.

- **The two paths.** With fewer than 16 rows, packing would copy the whole weight matrix for a handful of products, so `few_rows` reads B where it is. It still adds the products of each element in the same order, so a decoded row has the same bits as the same row inside a training batch (the batched-prefill test checks this).
- **Threads.** A tile of C belongs to one task, and the K slices are added in order. No sum is ever split between threads, so the result does not depend on `OMP_NUM_THREADS`.

## 8.29 Flow: causal attention as blocked matrix products on the CPU

```mermaid
flowchart TD
    IN["qkv: [B, T, 3C], one (batch, head) pair:<br/>Q, K, V of T × h_s, read through strides"] --> TASK["parallel tasks: (pair, block of 64 query rows t₀ … t₁−1)"]
    subgraph FWD["forward, one task"]
        direction TB
        S["gemm: S = Q_block Kᵀ<br/>only keys 0 … t₁−1"] --> SM["per row t: softmax of S·(1/√h_s) over 0 … t<br/>entries t+1 … t₁−1 set to 0"]
        SM --> DR{"dropout?"}
        DR -- yes --> PM["P = weights × mask (scratch copy)"]
        DR -- no --> PV
        PM --> PV["gemm: O_block += P V"]
    end
    TASK --> S
    PV --> OUT["out: [B, T, C] → proj"]
    DEC["decoding: attend_cached(one row, KV cache)"] --> SAME["the same gemm calls with 1 row:<br/>same multiply-add chain per element,<br/>extra zero weights add exactly 0"]
    SAME --> OUT
    subgraph BWD["backward, one pair (or gemm split when pairs are few and large)"]
        direction TB
        DW["gemm: dW = dO Vᵀ (lower triangle)"] --> DS["per row: dS = att · (dW·mask − Σ att·dW·mask) / √h_s"]
        DS --> DQ["gemm: dQ += dS K"]
        DS --> DV["gemm: dV += Wᵀ dO, dK += dSᵀ Q<br/>(rows from the diagonal down)"]
    end
```

**How to read it.** Attention is two matrix products around a softmax, so it uses the blocked `gemm` of chapter 2.8 (flow 8.28) instead of a dot product per score (chapter 2.8.1).

- **Causal blocks.** A block of query rows ends at $t_1$, so it needs only the keys before $t_1$. Every product skips the zero upper triangle except inside the block, where the softmax writes the zeros.
- **Same bits when decoding.** A cached decoding step runs the same `gemm` on one row. Each score and output element is the same chain of multiply-adds; the full pass only adds terms of weight exactly 0. The batched-prefill and KV-cache tests of `test_lm` check this.
- **Tasks.** In the forward pass every (pair, row block) is independent. In the backward pass a pair writes $dK$ and $dV$ rows that every later query touches, so a pair is one task; when there are fewer pairs than threads and each is large, `gemm` splits each product over the threads instead. Results do not depend on the thread count either way.

## 8.30 Flow: one Linear layer with 16-bit products (mixed precision)

```mermaid
flowchart TD
    MW["master weights W, b: float<br/>(AdamW moments and gradients: float)"]
    X["input X: float"] --> RX["round X to bf16 / fp16<br/>(nearest, ties to even)"]
    MW --> RW["round W (again for every product,<br/>freed right after)"]
    RX --> KEEP["keep X̃ for backward:<br/>half the memory of a float copy"]
    RX --> FWD["Y = X̃ W̃ᵀ + b<br/>products of 16-bit values, float sums"]
    RW --> FWD
    FWD --> Y["output Y: float → GELU, attention, LayerNorm in float"]
    DY["gradient dY: float<br/>(fp16: times the loss scale S)"] --> RDY["round dY once"]
    RDY --> DX["dX = dỸ W̃ (float sums)"]
    RDY --> DW["dW += dỸᵀ X̃ (float sums)"]
    KEEP --> DW
    RW --> DX
    DY --> DB["db += column sums of dY (float)"]
    DW --> UNS{"fp16: divide all gradients by S;<br/>norm finite?"}
    UNS -- yes --> STEP["clip, AdamW step on the float weights"]
    UNS -- "no (overflow)" --> SKIP["skip the step, S ÷ 2"]
    STEP --> MW
    subgraph WHERE["where the product runs"]
        direction LR
        CPU["CPU: gemm_ex converts while packing<br/>(AVX2 shift / F16C), same micro-kernel:<br/>bit-identical to float on rounded values"]
        GPU["GPU: cublasGemmEx, 16-bit A and B,<br/>CUBLAS_COMPUTE_32F on the tensor cores"]
    end
    FWD -.-> WHERE
```

**How to read it.** Only the inputs of the three products of a linear layer are 16-bit; every sum and everything else stays float (chapter 2.8.2).

- **Master weights.** AdamW updates float weights. Each product rounds them again, so an update far below the spacing of bf16 still accumulates in the float copy and shows up once it crosses a rounding boundary.
- **What memory it saves.** The layer keeps the rounded input $\tilde X$ instead of a float copy; the rounded weights live only during a product. Attention weights, LayerNorm and GELU inputs stay float, so a whole training step needs about 11–13 % less GPU memory (chapter 6.30), not half.
- **Loss scaling.** Only fp16 needs the scale $S$: small gradients would fall below $2^{-24}$. An overflow shows up as an infinite or NaN gradient norm; that step is skipped and $S$ halved, so the weights never see it.

## 8.31 Flow: one generation step with the KV cache on the GPU

```mermaid
flowchart TD
    HOST["host: new token ids, one or more per sequence"] --> STEP["KvStep: one upload per step<br/>per new row: sequence, cache row, position"]
    HOST --> EMB["embedding rows gathered on the GPU<br/>(wte, + wpe with learned positions)"]
    EMB --> LN1["LayerNorm"]
    subgraph LAYER["each layer l (all on the GPU)"]
        LN1 --> QKV["qkv projection (cuBLAS)"]
        QKV --> APP["kv_append: RoPE on q and k,<br/>k and v into the cache rows"]
        STEP -.-> APP
        APP --> ATT["kv_attend: one block per (row, head),<br/>scores over cache rows 0..slot, softmax, Σ p·v"]
        CACHE[("cache buffer per sequence<br/>[L, 2, block_size, C]")] <--> APP
        CACHE --> ATT
        ATT --> PROJ["output projection"] --> ADD1["+ residual"] --> MLP["LayerNorm, fc, GELU, fc_proj"] --> ADD2["+ residual"]
    end
    ADD2 --> LAST["last row of each sequence"] --> HEAD["ln_f and the head"] --> LOGITS["logits [S, V] → host:<br/>the only download of the step"]
    LOGITS --> SAMPLE["sampling on the host"] --> HOST
```

**How to read it.** The cache stays where the attention runs (section 4.10, chapter 6.32).

- **Placement follows the data.** After the embedding gathers its rows on the GPU, every layer finds its input there and runs there. Only the step's small row table goes up, and only the logits come down.
- **Two new kernels per layer.** `kv_append` writes the new keys and values; `kv_attend` reads all cached rows of one head, one block per new row and head. Prompts of different lengths share one step, because each row names its own sequence and cache row.
- **Full cache.** With RoPE the rows of every layer move down by one (a copy into a second buffer); with learned positions the cache is rebuilt by a prefill of the last half of the window, as on the host.

## 8.32 Flow: a decoding step, fused launches and its CUDA graph

```mermaid
flowchart TD
    P["new prompt: prefill (packed rows, no graph)<br/>the graph of the last prompt is dropped"] --> D{"decoding step:<br/>one new token per sequence?"}
    D -- "no (prefill rows)" --> F["fused launches"]
    D -- yes --> W{"first decoding step<br/>after the prompt?"}
    W -- yes --> F
    W -- no --> G{"graph recorded?"}
    G -- no --> R["record: stream capture of one fused step<br/>buffers from the graph's own pool,<br/>attention sized for block_size rows"]
    R --> OK{"capture ok?"}
    OK -- no --> X["drop it; plain fused launches<br/>until the next prompt"] --> F
    OK -- yes --> L
    G -- yes --> U["upload the step table into the same buffer:<br/>cache pointers, rows, positions, token ids"] --> L["one graph launch:<br/>embedding, L × (4 products + 5 fused kernels), head"]
    F --> O["logits → host, sampling"]
    L --> O
    O --> D
    subgraph FUSED["one layer, fused (9 launches instead of 15)"]
        direction LR
        A1["qkv product"] --> A2["kv_append + qkv bias"] --> A3["kv_attend"] --> A4["proj product"] --> A5["bias + residual + ln2"] --> A6["fc product"] --> A7["bias + GELU"] --> A8["fc_proj product"] --> A9["bias + residual + next LayerNorm"]
    end
```

**How to read it.** The graph saves launches, not arithmetic (section 4.10, chapter 6.33).

- **When there is no graph.** The first decoding step after a prompt runs with fused launches, so every weight reaches the GPU before anything is recorded. Prefill steps (several rows per sequence) never use the graph.
- **Recording runs nothing.** The first replay right after recording computes that step. Later steps only upload the step table and launch the graph.
- **The fused layer.** Each Linear layer's bias goes into the next element-wise kernel. The last kernel of a layer applies the next layer's `ln1` (or `ln_f`), so the following product reads normalized rows directly. Plain, fused and graph give the same logits bit for bit.

## 8.33 Flow: generation with 16-bit weights

```mermaid
flowchart LR
    P["new prompt (reset)"] --> S["16-bit copies marked stale"]
    S --> C{"first fused step<br/>with --gen-precision bf16 / fp16?"}
    C -- "copies stale" --> R["round on the GPU once:<br/>L × (qkv, proj, fc, fc_proj) + head<br/>fp32 weights stay for embedding and prefill"]
    C -- "copies current" --> Q
    R --> Q
    subgraph PROD["each product of a fused or graph step"]
        direction LR
        X["input rows, float"] --> XR["round rows to 16 bits"]
        XR --> G["cublasGemmEx:<br/>16-bit × 16-bit, float sums"]
        W["16-bit weight copy"] --> G
        G --> Y["output rows, float"]
    end
    Q["step"] --> PROD
    PROD --> K["fused kernels in float:<br/>bias, GELU, residual, LayerNorm,<br/>KV cache and attention"]
    K --> O["logits, float → host, sampling"]
```

**How to read it.** Only the operands of the products are 16-bit (section 4.10, chapter 6.34).

- **When the copies are made.** After each new prompt they are marked stale and rounded again before the first fused step, outside any graph recording, so the graph always reads current copies at fixed addresses.
- **What a product does.** It rounds its input rows to the weights' format (one extra launch), multiplies 16-bit by 16-bit with float sums, and writes float rows. The kernels between the products are the fused float kernels of 8.32.
- **What it buys.** Half the bytes of weights per token: 1.4× for GPT-2 small, where a step is bound by memory bandwidth. The logits change by the rounding, so fp32 stays the default.

---

## 8.34 Flow: how a step's logits leave the GPU

```mermaid
flowchart TB
    A["generate / generate_batch: next step"] --> B{"KV cache on the GPU, top-k 1,<br/>no repetition controls,<br/>at least 2^15 logits in the step?"}
    B -- "no" --> N["continue_generation(_batch)"]
    B -- "yes" --> G["continue_generation(_batch)_greedy"]
    N --> L["step on the GPU: logits S × V"]
    G --> L2["step on the GPU: logits S × V"]
    L --> P["copy into the page-locked buffer,<br/>one tensor per sequence (parallel)"]
    L2 --> K["argmax_rows: one block per sequence<br/>first index of the largest logit,<br/>-1 if tied or not finite"]
    K --> I["copy S token ids (4 bytes each)"]
    I --> T{"any -1?"}
    T -- "no" --> D["token = id; the random number is drawn anyway"]
    T -- "yes" --> P
    P --> S["sample_token_u per sequence, in parallel<br/>(repetition controls, top-k, top-p)"]
    D --> O["append tokens, check stop tokens"]
    S --> O
```

**How to read it.** The right branch is taken only for greedy decoding (section 3.7, chapter 6.36); every other way of sampling takes the left one, as before, but copies the logits through pinned memory.

- **Why the tokens stay the same.** The kernel applies the rule of `sample_token_u`'s one-pass greedy path: the first index of the largest logit, if it is the only one and every logit is finite. In the other cases it returns -1, the logits come back, and that sequence is sampled as before. The random number is drawn in both branches, so the random stream does not change.
- **What it saves.** For GPT-2 (50,257 logits) a batch of 8 copies 32 bytes instead of 1.6 MB and skips the host's pass over the logits: 1.23× in bf16. Steps with few logits (character models) keep the left branch, where one more kernel launch would cost more than it saves.

---

## 8.35 Flow: top-k candidates selected on the GPU

```mermaid
flowchart TB
    A["generate / generate_batch: next step"] --> B{"KV cache on the GPU, 1 < k ≤ 1024,<br/>no repetition controls,<br/>at least 2^15 logits in the step?"}
    B -- "no" --> N["continue_generation(_batch):<br/>all logits through pinned memory"]
    B -- "yes" --> G["continue_generation(_batch)_top_k"]
    G --> L["step on the GPU: logits S × V"]
    L --> R["top_k_rows: one block per sequence<br/>radix select, one byte of the key per pass:<br/>the exact k-th largest logit"]
    R --> C["collect every logit ≥ the k-th<br/>(ties included, at most k + 128)"]
    C --> I["copy ids and logits of the candidates,<br/>sort by id"]
    I --> E{"top_k_exact for every sequence?<br/>(finite, not too many ties,<br/>-1e9 gets probability 0)"}
    E -- "yes" --> D["sample_top_k_u: softmax and draw<br/>over the candidates only"]
    E -- "no" --> P["copy all logits into the page-locked buffer"]
    P --> S["sample_token_u for the sequences without candidates"]
    N --> S
    D --> O["append tokens, check stop tokens"]
    S --> O
```

**How to read it.** The right branch is taken for top-k sampling with k > 1, with or without top-p (section 3.7, chapter 6.37). Greedy decoding takes the branch of 8.34, and pure temperature sampling the left one.

- **Why the tokens stay the same.** On the host every logit below the k-th becomes −1e9, whose exponential is exactly 0 in the softmax. Leaving those zeros out changes no sum and no running total, so a softmax and a draw over the candidates in id order give the same token for every random number. `top_k_exact` checks that this holds; where it does not, that step copies all logits back as before.
- **What it saves.** For GPT-2 with k = 40 and 8 sequences, about 11 KB comes back instead of 1.6 MB, and the host sorts about 40 probabilities instead of 50,257 for top-p: top-k runs within 3 % of the greedy speed.

## 8.36 Flow: scoring the fixed request set

```mermaid
flowchart TB
    F["eval/requests_en.jsonl or requests_ko.jsonl<br/>100 requests: id, category, request,<br/>reference, include, exclude, max_words"] --> RD["read_request_set:<br/>unique ids, groups of alternatives"]
    RD --> G["evaluate_request_set: one chat prompt per request,<br/>greedy answers in batches (repetition controls optional)"]
    G --> A["answer text, ended with the end token or not"]
    A --> X{"include or exclude given?"}
    X -- "no (open request)" --> U{"longer than max_words?"}
    U -- "yes" --> W["wrong"]
    U -- "no" --> UN["unchecked: for a person<br/>or a stronger model"]
    X -- "yes" --> EX{"an exclude matched?"}
    EX -- "yes" --> W
    EX -- "no" --> IN{"include groups matched"}
    IN -- "none of them" --> W
    IN -- "all, within max_words" --> C["correct"]
    IN -- "some, or all but too long" --> P["partly"]
    A --> CH["chrF against the reference,<br/>repeated 10-character phrase"]
    C --> T["per category and overall:<br/>score = (correct + partly / 2) / checked,<br/>unfinished, mean chrF"]
    P --> T
    W --> T
    UN --> T
    CH --> T
    T --> O["table on stdout; --report-out JSON with checkpoint,<br/>set fingerprint, settings and command;<br/>--answers-out one line per request"]
```

**How to read it.** `lm_chat --eval-set` follows this flow for every request of a set (M6 phase 5, section 5.4 "Request sets", chapter 6.38). The checks only look for texts in the answer; they do not understand it.

- **Groups of alternatives.** Each `include` group lists ways to say one required part of the answer (`["autumn", "fall"]`). An answer that has some parts and misses others is *partly*. An `exclude` text, typically the common wrong answer, makes it *wrong* even if the right one is there too, so an answer that lists every option does not pass.
- **Open requests stay open.** Poems, stories and advice have no checks; they get chrF against one reference, which rewards wording close to that reference rather than a good answer. A word limit alone can make such an answer wrong but never correct, so a short piece of nonsense does not score.
- **The report names its inputs.** The fingerprint of the request set, the checkpoint, the decoding settings and the command line are written next to the numbers, so a score can be traced and compared only with scores of the same set.

---

## 8.37 Flow: calculator calls during generation

```mermaid
flowchart TB
    P["chat prompts, one per request<br/>(lm_chat --calculator)"] --> GB["generate_batch on every answer not yet done,<br/>stops at end token, at each token that contains '=',<br/>or at the answer's own token limit"]
    GB --> S{"why did this answer stop?"}
    S -- "end token or token limit" --> D["done"]
    S -- "a token with '='" --> O{"answer so far ends with<br/>an open call &lt;&lt;expr= ?"}
    O -- "no" --> M{"does the answer end with &lt;&lt;expr= <br/>up to the '=' of the last token?<br/>(a token such as '=1' of KoGPT2)"}
    M -- "no (an '=' of the text)" --> GB
    M -- "yes: drop that token,<br/>keep its text up to '='" --> K
    O -- "yes" --> K{"--check-calls: does every number of expr<br/>appear in the request or as an earlier result?"}
    K -- "yes, or no check" --> E
    K -- "no: as many unused request numbers<br/>as unsupported ones, each a near miss" --> RP["repair_call_numbers: replace them,<br/>cut the answer back to '&lt;&lt;'<br/>and write the repaired call"] --> E
    K -- "no clear replacement" --> E
    E{"evaluate_expression(expr):<br/>numbers, + - * / ^, ( ), sqrt"}
    E -- "not an expression" --> F["failed call: the model<br/>writes the result itself"] --> GB
    E -- "value v" --> AP["append tokens that continue the answer with<br/>format_number(v) + '&gt;&gt;' and no added space<br/>(within the token limit)"] --> GB
    D --> R["raw answer: 17 times 23 is &lt;&lt;17*23=391&gt;&gt;391."]
    R --> ST["strip_calculator_calls:<br/>17 times 23 is 391."]
    ST --> SC["printed and scored: --eval exact match,<br/>--eval-set checks; --answers-out keeps raw"]
```

**How to read it.** `lm_chat --calculator` follows this loop (section 5.4, `include/nn/data/calculator.h`, chapter 6.40). The model is the same; only the generation around it changes.

- **Pausing costs a re-read.** Generation pauses at every token whose text contains '=', because only then can an open call `<<expr=` end. The paused answers are continued together in one new batch, each re-read from its prompt: simple, and cheap for answers of a few calls.
- **The program writes only the result.** It appends the value and `>>`; the model writes the call before it and copies the value after it. An '=' outside a call, or a call that is no expression, leaves the answer to the model.
- **The appended tokens read as the training text did.** A Metaspace tokenizer (KoGPT2) puts "▁" in front of any text it encodes, so "12>>" encoded alone would read " 12>>". The result is therefore encoded after a character whose tokens are dropped, and kept only if the answer then reads exactly as the text plus the result. A token that holds the call's '=' and more ("=1") is replaced by its text up to the '=' before the result is appended (chapter 6.41).
- **A call can be checked against the request.** With `--check-calls` the numbers of `<<expr=` are compared with those of the last user message. Each request number supports one number of the call, and so does a result of an earlier call. If some call numbers are unsupported and exactly as many request numbers are left, each is replaced by one that looks like the same number miscopied (same kind, at most one digit longer or shorter, at most half the digits changed). The model's tokens of the call are then replaced by the repaired call before the result is appended. Numbers the request does not write in digits ("three boxes", the 2 of a halving) leave no request number over, so those calls pass unchanged (chapter 6.43).
- **Other tools use the same loop.** With `lm_chat --detector` the answer also pauses at `<<detect(@1)=`, and the registry's tool gives the result. That flow, and how only calls that exist can be written, is in [chapter 11.6](11_tools.md).
- **What is scored has no calls.** The calls are removed from the answer and from the reference before exact match and the request-set checks, so answers with and without the calculator are scored alike.

---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^mermaid]: Mermaid (MIT License), https://mermaid.js.org; GitHub renders `mermaid` code blocks in Markdown.
[^gpt2]: A. Radford et al., "Language models are unsupervised multitask learners," OpenAI technical report, 2019 (GPT-2: pre-LN, residual projection initialization scaled by 1/√N of residual layers, model sizes).
[^patent_p1]: US 10,452,978 B2, "Attention-based sequence transduction neural networks," Google LLC, priority 2017-05-23, granted 2019-10-22, status Active (patent P1 in chapter 9.5). Not legal advice.
[^vaswani]: A. Vaswani et al., "Attention is all you need," *NeurIPS*, 2017. arXiv:1706.03762.
[^rumelhart]: D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors," *Nature* 323, 533–536, 1986.
