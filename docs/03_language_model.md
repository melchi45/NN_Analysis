# 3. From a classifier to a language model

Structurally, the iris classifier and a language model are almost the same thing. Both are **"a classifier that looks at an input and picks one of K classes"**. Only three things differ:

1. The classes are not 3 kinds of flowers but the **V tokens of a vocabulary**.
2. The input is not a real-valued vector but **the previous tokens**, which need an **embedding** to become numbers.
3. Nobody labels the data: **the text itself is the answer** (the next character). This is called self-supervised learning.

---

## 3.1 Softmax and cross-entropy

The raw output scores (logits) $z \in \mathbb{R}^V$ are turned into probabilities:

$$
p_i = \mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

The loss is the negative log-probability of the correct class $y$:[^bengio2003]

$$
L = -\log p_y
$$

**Gradient**: since $\dfrac{\partial p_y}{\partial z_i} = p_y(\mathbb{1}[i=y] - p_i)$,

$$
\frac{\partial L}{\partial z_i} = -\frac{1}{p_y}\, p_y(\mathbb{1}[i=y]-p_i) = p_i - \mathbb{1}[i=y]
$$

That is **"predicted probability minus one-hot target"**. The sigmoid + MSE gradient $(a-t)\,a(1-a)$ goes to zero when an output saturates near 0 or 1 ($a(1-a)\to 0$), and learning stalls. Softmax CE has no such factor: the more wrong a prediction is, the larger its gradient. With the batch average, the implementation returns $(p - \text{onehot})/N$ (`src/loss.cpp`).

For numerical stability, $\max_j z_j$ is subtracted before exponentiation (`ops::softmax_row`).

**Baseline**: a model that knows nothing gives every character probability $1/V$, so its loss is $\ln V$ (for the sample text V=49 → 3.89). **Everything the loss drops below $\ln V$ is what the model has learned.** The exponential of the loss, $e^{L}$, is the perplexity[^shannon]: roughly "how many characters the model is choosing between on average". `lm_eval` (section 5.4) computes both exactly over a held-out text, and also bits per character, $L/\ln 2$ per character, which stays comparable when a tokenizer puts several characters in one token.

---

## 3.2 AdamW

In a language model, gradient magnitudes differ a lot between parameters (for example, the embeddings of frequent and of rare characters). Adam tracks the first and second moments[^adam] of each parameter's gradient and adapts the step size per parameter:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat m_t &= m_t/(1-\beta_1^t), \quad \hat v_t = v_t/(1-\beta_2^t) \\
\theta &\leftarrow \theta - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta\right)
\end{aligned}
$$

- Bias correction ($1-\beta^t$) compensates for the underestimate caused by initializing $m, v$ at 0.
- **Decoupled weight decay** (the $\lambda\theta$ term, AdamW)[^adamw] pulls weights toward 0 independently of the gradient. It is applied only to matrices (2 or more dimensions), not to biases or LayerNorm parameters (`src/optim.cpp`).
- GPT training uses $\beta_2=0.95$ and $\lambda=0.1$ (GPT-2/3 practice).[^gpt3]

### Learning-rate schedule and gradient clipping
- **Warmup + cosine decay** (`cosine_lr`): for the first few percent of the steps, the learning rate rises linearly from 0 to its maximum, because Adam's variance estimates are unreliable at the start. It then decays along a cosine curve[^sgdr] to 10% of the maximum.
- **Global norm clipping** (`clip_grad_norm`): if the L2 norm of all gradients exceeds 1.0, all gradients are scaled down proportionally. This prevents the occasional gradient spikes[^pascanu] early in attention training.

---

## 3.3 Tokenization

`CharTokenizer` in `include/nn/data/tokenizer.h`:

1. Reads the file as UTF-8, normalizes CRLF to LF and strips a BOM, so Windows and Linux checkouts give the same tokens.
2. Decodes UTF-8 into Unicode code points[^rfc3629], so **one Korean syllable is also one token**.
3. The sorted list of code points that occur is the vocabulary, and the index in it is the token ID.

```
"The cat" → [T, h, e, ␠, c, a, t] → [id(T), id(h), id(e), id(␠), ...]
```
(IDs follow the sort order; for example `\n` (U+000A) and the space (U+0020) have small code points and get the first IDs.)

Real LLMs use sub-word tokenizers such as BPE (byte pair encoding).[^bpe] Sequences become 3–4× shorter than with characters, so the same context length covers more text. Character tokenization is simpler and has a small vocabulary, which makes it a good fit for learning.

### BPE tokenizer (`--tokenizer bpe --vocab N`)

`BpeTokenizer` (`include/nn/data/bpe_tokenizer.h`) starts from the character vocabulary and learns merges on the training text:

```
seq = characters of the text (ids 0 .. B-1)
for new_id = B, B+1, ... until vocab_size:
    count every adjacent pair (a, b) in seq
    pick the most frequent pair (ties: smallest a, then smallest b -> deterministic)
    stop if it occurs fewer than 2 times
    record merge (a, b) -> new_id, replace every "a b" in seq by new_id
```

- **Encoding** splits a new text into characters and applies the learned merges **in training order**, which reproduces the training segmentation exactly. **Decoding** concatenates the strings of the tokens, so `decode(encode(text)) == text` (tested, including Korean text).
- **Simplifications** compared with GPT-2: the base symbols are the characters (code points) of the training text instead of the 256 bytes, so unseen characters are skipped. There is also no pre-splitting into words, so merges may span spaces (for example `"e "` or `" the"`).
- **Cost**: pair counting uses a dense $n \times n$ table, which is fast for a few hundred tokens but grows as $O(V^2)$ per merge. The byte-level tokenizer below trains incrementally instead.
- **Comparing models**: a token now stands for several characters, so a loss per token is not comparable across tokenizers. `gpt_train` therefore also prints the **loss per character** $=$ loss per token $/$ (characters per token), measured on the whole text.

On tiny-shakespeare, a 512-token vocabulary encodes 2.217 characters per token (chapter 6.9).

### Byte-level BPE (`--tokenizer bytebpe --vocab N`)

`ByteBpeTokenizer` (`include/nn/data/byte_bpe.h`) follows GPT-2[^gpt2] in the two places where `BpeTokenizer` simplifies.

- **Bytes as the base.** Ids 0–255 are the byte values, and merge k creates id 256 + k. Every UTF-8 text can be encoded, including characters never seen in training, emoji and invalid bytes, so nothing is skipped. A Korean syllable is 3 bytes and starts as 3 tokens until merges join them. A token can end in the middle of a character; `decode()` of a whole sequence still returns the text byte for byte.
- **Pre-splitting.** Before any merge, the text is cut into chunks by GPT-2's pattern, and merges never cross a chunk boundary:

```
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
"Hello world's  3.14!" -> "Hello" " world" "'s" " " " 3" "." "14" "!"
```

  A word keeps its leading space (`" world"`), so a word gets the same tokens wherever it stands in a sentence. White space before a word gives up its last space to the word. The letter, number and space classes come from Unicode tables generated by `tools/gen_unicode_classes.py` (Unicode 15.0), so Korean and other scripts count as letters.

Training counts each distinct chunk once with its frequency. The pair counts are updated incrementally: a merge recounts only the chunks that contain the merged pair, and a heap gives the most frequent pair (ties: smallest a, then smallest b). A test checks that this gives exactly the merges of recounting every pair at every step. Encoding merges, inside each chunk, the adjacent pair that was learned first, until no pair has a merge, as GPT-2 does.

On tiny-shakespeare, training takes 0.14 s for 512 tokens and 0.18 s for 8,192, against 7.7 s for 2,048 with `BpeTokenizer` (chapter 6.17).

**Large texts in segments.** Splitting a whole text at once first decodes every character into a record of 24 bytes, so a corpus of 2.2 GB would need about 53 GB. `gpt2_segments` therefore cuts the text about every MiB, at a newline that stands between two printable ASCII characters (`"end.\nOnce"`). There the newline is a chunk of its own, and the pattern looks at most two characters ahead, never across it. So each segment splits exactly as it would inside the whole text, and a test checks this on text cut every 64 bytes. Training counts the chunks of groups of segments on all threads and adds the counts. Encoding gives each group a cache of its own and joins the groups' ids in order. Both give the same result as a single pass, which a test checks on a 5 MB text. On the 2.2 GB TinyStories corpus, training 8,192 tokens takes 7 s and encoding takes 14 s on 20 threads (chapter 6.31).

**What bytes cost in other languages.** GPT-2's merges were learned on English web text. On the Dolly conversations of chapter 6.23, its tokens cover 4.31 characters of English but only 0.49 characters of Korean, so a Korean conversation takes about 4.4 times as many tokens for the same content. A Hangul syllable is three UTF-8 bytes, usually two or three tokens. A model can then write a wrong byte in the middle of a syllable and produce invalid UTF-8 (chapter 6.24).

**GPT-2's own vocabulary.** `ByteBpeTokenizer::from_gpt2` loads GPT-2's `vocab.json` and `merges.txt` (`gpt2_import` does this, chapter 6.18). GPT-2 writes every token as printable characters: the printable bytes `!`–`~`, 0xA1–0xAC and 0xAE–0xFF stand for themselves, and the n-th remaining byte is the character U+0100 + n, so a space is `Ġ` (U+0120) and `"Ġthe"` is the token " the". Its 256 byte tokens are numbered in that order (`!` is 0, a space is 220), not by byte value, so the tokenizer keeps a byte → id table; merge k still creates id 256 + k (checked while loading), and id 50256, `<|endoftext|>`, follows as a special token that decodes to its text. On tiny-shakespeare (338,025 tokens) and on mixed Korean, emoji and white-space text the ids equal those of Hugging Face's GPT-2 tokenizer exactly (`tools/gpt2_reference.py`).

### Character BPE with word markers (KoGPT2's vocabulary)

KoGPT2[^kogpt2] is GPT-2 small trained on Korean text, with its own vocabulary of 51,200 tokens in the format of Hugging Face tokenizers (`tokenizer.json`). It is not byte-level: a token is a string of characters, and a space is written `▁` (U+2581) as in SentencePiece[^sentencepiece]. `SpBpeTokenizer` (`include/nn/data/sp_bpe.h`, kind `spbpe`) reads that file (`SpBpeTokenizer::from_hf_json`) and encodes as the library does:

1. **Added tokens.** 266 emoticons and emoji (`:-)`, `😀`) are tokens of their own and are matched in the raw text first, longest match leftmost; the text between them is encoded piece by piece. Control tokens of the form `<...>` (`<s>`, `</s>`, `<usr>`, `<sys>`, `<unk>`, `<unused0>` ... ) are never matched, so typed text cannot produce them.
2. **NFKC normalization**[^uax15]. Compatibility characters become their plain form: full-width `Ａ` becomes `A`, `①` becomes `1`, and compatibility jamo `ㄱㅏ` compose into `가`. The table (4,928 mappings and 941 compositions of Unicode 15.0) is generated by `tools/gen_nfkc.py` into `src/data/nfkc_table.inc`; Hangul syllables are composed by the formula of the Unicode standard. Combining marks are not reordered, which the Korean texts here never need.
3. **Metaspace.** Every space becomes `▁`, a `▁` is put in front of the piece, and the piece is split before every `▁`, so `"  두"` gives `▁` and `▁두`. A newline is an ordinary character inside a word.
4. **BPE.** A word starts as its characters, and the adjacent pair with the lowest merge rank is merged until none is left (42,185 merges). A character outside the vocabulary becomes `<unk>` (id 5); there is no byte fallback, so nothing can produce invalid UTF-8.

Decoding writes `▁` as a space and drops the one space the encoder put in front. On the Korean Dolly texts of chapter 6.24 (786,132 and 40,101 tokens), `data/sample.txt` and text with emoticons, the ids equal those of Hugging Face tokenizers (`tools/kogpt2_reference.py --ids`). A Korean token covers 2.39 characters, against 0.49 with GPT-2's bytes (chapter 6.25).

---

## 3.4 Embeddings

A token ID is a categorical value; its magnitude means nothing (ID 2 is not "twice" ID 1). Multiplying a one-hot vector $e_{id}\in\{0,1\}^V$ by a matrix $E\in\mathbb{R}^{V\times D}$ selects one row of $E$:

$$
\mathrm{emb}(id) = e_{id}^\top E = E_{id,:}
$$

An embedding is therefore "a Linear layer without the multiplication". The forward pass is a row lookup and the backward pass **accumulates** gradients into the used rows. If a token occurs several times in a batch, the gradients must be added; the gradient check tests exactly that case (repeated IDs).

$$
\frac{\partial L}{\partial E_{v,:}} = \sum_{k:\,id_k = v} \frac{\partial L}{\partial y_k}
$$

As training proceeds, the vectors of characters that are used in similar ways (vowels, digits, …) move closer together.

---

## 3.5 Next-token prediction and data layout

From a text $t_1 t_2 \dots t_M$:

- **Window** (CharMLP): input $t_{i..i+n-1}$, target $t_{i+n}$ → `TextDataset::window_batch`
- **Sequence** (GPT): input $t_{i..i+T-1}$, targets $t_{i+1..i+T}$; one sequence trains $T$ predictions at once → `TextDataset::sequence_batch`

The last 10% of the text is held out **for validation** and never used for training. A corpus that comes with its own validation file gives it with `--val-text`; the tokenizer is then built from the training text only. The training loss alone cannot tell memorization from generalization.

---

## 3.6 Character MLP language model (Bengio et al., 2003)

`include/nn/models/char_mlp.h`

```
previous n character ids ─ Embedding(V,D) ─▶ [B, n, D] ─ reshape ─▶ [B, n·D]
   ─ Linear(n·D, H) ─ tanh ─ Linear(H, V) ─▶ logits [B, V] ─ softmax CE
```

- Defaults: n=8, D=24, H=256 → 63,177 parameters on the sample text (V=49)
- Compared with the chapter 2 MLP, **only the embedding at the input and the V-way softmax at the output are new**.[^bengio2003]
- The output weights are scaled by 0.1 at initialization, so the first predictions are close to uniform (loss ≈ ln V).

**Limitation**: the context length $n$ is fixed and every input position has its own weights (`fc1` has a separate block of columns per position). What the model learns about "an e three characters back" is not shared with "an e five characters back", and the parameter count grows linearly with $n$. The attention in chapter 4 solves this.

---

## 3.7 Generating text (sampling)

How a trained model writes text (`generate()`, `src/models/language_model.cpp`):

```
prompt = encode("The ")
repeat:
    logits = model.next_token_logits(prompt)     # V scores for the last position
    (repetition controls change the logits of tokens already generated)
    p = softmax(logits / temperature)
    (with top-k, every token outside the k best gets probability 0)
    (with top-p, only the most likely tokens whose p adds up to top_p stay; renormalize)
    next ~ Categorical(p)                        # random draw proportional to p
    prompt.append(next)
```

- **Temperature** $\tau$[^temperature]: $\mathrm{softmax}(z/\tau)$. With $\tau<1$ the distribution gets sharper (safe but repetitive text); with $\tau>1$ it gets flatter (creative but more errors).
- **Top-k**: sample only among the k most likely tokens[^topk], so unlikely odd characters do not slip in. `top_k=1` always picks the maximum (greedy decoding); a test checks that it is deterministic. With a single largest logit, top-k keeps only it, the softmax gives it probability exactly 1, and the draw returns it whatever the random number; `sample_token` then finds it in one pass over the logits and skips the selection, the softmax and the sum (ties still take the full path). It still draws its one random number, so the random stream after it is the same (chapter 6.35). With the KV cache on the GPU the same rule runs there: a kernel finds each sequence's largest logit and reports a tie or a value that is not finite, and only the token ids come back; a sequence with a tie gets its logits and takes the full path (chapter 6.36). Top-k with k > 1 runs the same way: the GPU finds the k-th largest logit of each sequence and sends back only the logits at least that large with their ids, and the host computes the softmax and the draw over those alone. That gives the same token, because every other logit, set to -1e9, has probability exactly 0 in the full softmax too; where it would not (a logit that is not finite, more than k + 128 candidates through ties, or a temperature so high that -1e9 keeps some probability) the logits come back and the full path runs (chapter 6.37).
- **Top-p (nucleus)**[^holtzman]: sort the tokens by probability (after the temperature), keep the smallest set $S$ whose probabilities add up to at least $p$, and sample from it renormalized:

$$
S = \{v_1, \dots, v_m\},\ m = \min\{m : \textstyle\sum_{i\le m} p_{v_i} \ge p\},\qquad p'(v) = \frac{p_v}{\sum_{u\in S} p_u}\ (v \in S),\ 0 \text{ otherwise}
$$

  Unlike top-k, the number of candidates follows the model's confidence: after `"The United"` a handful of tokens can hold 90 % of the probability, while after a full stop hundreds may share it. Ties are broken by the smaller id, so the set is deterministic; `top_p = 1` turns it off and gives exactly the draws of plain sampling, and a tiny `top_p` keeps only the most likely token (greedy). Order in `sample_token`: top-k on the logits, softmax with the temperature, then top-p. Chapter 6.19 compares the settings on GPT-2.
- **Repetition controls** (`apply_repetition_controls`, applied to the logits before top-k). Greedy decoding of a small model tends to fall into loops: once a sentence has been written, writing it again becomes the most likely continuation[^holtzman]. Two remedies change the logits $z$ of the next token, using the tokens $H$ generated so far (the prompt counts only with `penalize_prompt`):
  - *Repetition penalty* $\theta$[^keskar]: for every distinct token $v \in H$, $z_v \leftarrow z_v/\theta$ if $z_v > 0$, else $z_v \leftarrow z_v\,\theta$. With $\theta > 1$ the token always becomes less likely, however often it occurred; $\theta = 1$ is off.
  - *No-repeat n-gram* $n$[^paulus]: if the last $n-1$ tokens occurred before, followed by a token $t$, then $z_t \leftarrow -10^9$: no n-gram of tokens occurs twice. $n = 0$ is off.

  Stop tokens are exempt from both, so an answer can always end. Both keep greedy decoding deterministic, and `generate_batch` gives the same tokens as `generate` per prompt (`test_lm`). Chapter 6.26 measures them on the Korean assistant of 6.25.

---

## 3.8 Overfitting and early stopping

With little data (the sample text has about 9,300 characters) the model **memorizes** the text: the training loss keeps falling while the validation loss starts to rise at some point (see the real curves in chapter 6). Countermeasures:

| Method | In this project |
|---|---|
| Early stopping (save at the lowest validation loss) | ✅ `charlm_train` and `gpt_train` save the best-validation checkpoint |
| Weight decay | ✅ AdamW |
| More data | `--text FILE`; tiny-shakespeare results in chapter 6.9 |
| Dropout[^dropout] | ✅ `gpt_train --dropout p` (off by default; see section 4.15) |

---

## 3.9 Checkpoint format

`include/nn/serialize.h`. A little-endian binary format, so the same file can be read on any OS and with any compiler.

```
"NNCK"  u32 version(=2)
string  model_type            ("char_mlp" | "gpt")
u32 n,  n × (string key, i32 value)     # model config (vocab_size, n_layer, rope, ...)
string  tokenizer_kind        ("char" | "bpe" | "bytebpe" | "spbpe" | "chat")   # version 2 only
[chat: string inner_kind]                # "char" | "bpe" | "bytebpe" | "spbpe"; then the inner tokenizer
u32 V,  V × u32 codepoint                # character vocabulary (char, bpe)
[bpe:  u32 M, M × (i32 a, i32 b)]        # merge table
[bytebpe: u32 1, u32 1, u32 M, M × (i32 a, i32 b)]   # format, pre-split (GPT-2), merges; no character table
[bytebpe: u32 2, ... as format 1, u32 has_map, 256 × i32 byte id, u32 S, S × string]   # GPT-2's vocabulary
[spbpe: u32 V, V × string, u32 M, M × (u32 a, u32 b, u32 result), u32 A, A × u32 id, i32 unk, u32 nfkc]
[chat: u32 3]                            # number of special tokens appended (section 4.19)
[chat: u32 259, 3 × u32 id]              # or: the vocabulary's own ids for user, assistant, end
u32 P,  P × (string name, u32 ndim, ndim × i32, float32[])   # parameters
```

`lm_generate` looks at `model_type`, constructs the matching model and loads the weights. Any mismatch in a parameter name or shape is an error. Version-1 files (written before the tokenizer kind existed) are read as character-tokenizer checkpoints; a test writes such a file by hand and loads it. Model options added later (`tie_weights`, `dropout_permille`, `rope`) default to 0 when a key is missing, so older checkpoints keep working.

A chat checkpoint (`gpt_train --chat`, section 4.19) wraps the char or BPE tokenizer: its vocabulary is the inner one plus three special tokens at the end, so the file format of the weights does not change. A vocabulary that already has role and end tokens (KoGPT2: `<usr>`, `<sys>`, `</s>`) uses those ids instead and does not grow (chapter 6.25).

A separate **training-state** file (`--state`, section 4.13) holds what is needed to resume training exactly. It is not needed for inference.

---

### Sources

Full bibliography, patents and licensing: see [chapter 9](09_references_ip.md).

[^bengio2003]: Y. Bengio, R. Ducharme, P. Vincent and C. Jauvin, "A neural probabilistic language model," *JMLR* 3, 1137–1155, 2003.
[^shannon]: C. E. Shannon, "Prediction and entropy of printed English," *Bell System Technical Journal* 30(1), 50–64, 1951.
[^adam]: D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," *ICLR*, 2015. arXiv:1412.6980.
[^adamw]: I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," *ICLR*, 2019. arXiv:1711.05101.
[^gpt3]: T. B. Brown et al., "Language models are few-shot learners," *NeurIPS*, 2020. arXiv:2005.14165 (Adam β₂ = 0.95, weight decay 0.1).
[^sgdr]: I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," *ICLR*, 2017. arXiv:1608.03983 (cosine schedule).
[^pascanu]: R. Pascanu, T. Mikolov and Y. Bengio, "On the difficulty of training recurrent neural networks," *ICML*, 2013. arXiv:1211.5063 (gradient-norm clipping).
[^rfc3629]: F. Yergeau, "UTF-8, a transformation format of ISO 10646," RFC 3629, IETF, 2003.
[^bpe]: R. Sennrich, B. Haddow and A. Birch, "Neural machine translation of rare words with subword units," *ACL*, 2016. arXiv:1508.07909.
[^gpt2]: A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever, "Language models are unsupervised multitask learners," OpenAI technical report, 2019 (section 2.2: byte-level BPE, no merges across character categories).
[^kogpt2]: SK Telecom, *KoGPT2* (skt/kogpt2-base-v2), https://github.com/SKT-AI/KoGPT2 and https://huggingface.co/skt/kogpt2-base-v2, **CC BY-NC-SA 4.0**.
[^sentencepiece]: T. Kudo and J. Richardson, "SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing," *EMNLP (demo)*, 2018. arXiv:1808.06226 (the `▁` word marker).
[^uax15]: Unicode Standard Annex #15, *Unicode Normalization Forms*, https://www.unicode.org/reports/tr15/ (NFKC).
[^temperature]: G. Hinton, O. Vinyals and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015 (softmax temperature).
[^topk]: A. Fan, M. Lewis and Y. Dauphin, "Hierarchical neural story generation," *ACL*, 2018. arXiv:1805.04833 (top-k sampling).
[^holtzman]: A. Holtzman, J. Buys, L. Du, M. Forbes and Y. Choi, "The curious case of neural text degeneration," *ICLR*, 2020. arXiv:1904.09751.
[^keskar]: N. S. Keskar, B. McCann, L. R. Varshney, C. Xiong and R. Socher, "CTRL: A conditional transformer language model for controllable generation," arXiv:1909.05858, 2019 (section 4.1: penalized sampling).
[^paulus]: R. Paulus, C. Xiong and R. Socher, "A deep reinforced model for abstractive summarization," *ICLR*, 2018. arXiv:1705.04304 (no repeated trigram at test time).
[^dropout]: N. Srivastava et al., "Dropout: A simple way to prevent neural networks from overfitting," *JMLR* 15, 1929–1958, 2014. Dropout is also covered by US 9,406,017 B2 (patent P2 in chapter 9.5).
