# 9. References, patents and intellectual property

This chapter collects the sources behind the methods used in this repository. They are grouped into academic papers, standards and specifications, software, data sets and patents. It also explains the licensing status of the code and data. The other chapters cite these sources in footnotes at the point where each method is used.

> **Not legal advice.** The patent and licensing notes are informational summaries of public records as of December 2026. They do not establish freedom to operate. Consult a qualified patent attorney before commercial use.

---

## 9.1 Academic papers

### Neurons, perceptrons and back-propagation (chapter 1)

| Key | Reference | Used for |
|---|---|---|
| [Rosenblatt 1958] | F. Rosenblatt, "The perceptron: A probabilistic model for information storage and organization in the brain," *Psychological Review*, 65(6), 386–408, 1958. | single neuron, weighted sum + threshold |
| [Widrow & Hoff 1960] | B. Widrow and M. E. Hoff, "Adaptive switching circuits," *IRE WESCON Convention Record*, Part 4, 96–104, 1960. | ADALINE and the delta rule (`classic/.../Adaline.h`) |
| [Minsky & Papert 1969] | M. Minsky and S. Papert, *Perceptrons: An Introduction to Computational Geometry*, MIT Press, 1969. | limits of a single layer (non-linearly separable data such as `cross.dat`) |
| [Werbos 1974] | P. J. Werbos, *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*, PhD thesis, Harvard University, 1974. | early formulation of back-propagation |
| [Rumelhart et al. 1986] | D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors," *Nature*, 323, 533–536, 1986. | back-propagation in multi-layer networks, momentum term |
| [Polyak 1964] | B. T. Polyak, "Some methods of speeding up the convergence of iteration methods," *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17, 1964. | momentum (heavy-ball method) |
| [Kruschke & Movellan 1991] | J. K. Kruschke and J. R. Movellan, "Benefits of gain: speeded learning and minimal hidden layers in back-propagation networks," *IEEE Transactions on Systems, Man, and Cybernetics*, 21(1), 273–280, 1991. | adaptive sigmoid steepness (`Steepness.h`, `classic_train --algo steepness`, section 1.9) |
| [Cybenko 1989] | G. Cybenko, "Approximation by superpositions of a sigmoidal function," *Mathematics of Control, Signals and Systems*, 2, 303–314, 1989. | why one hidden layer of sigmoids is expressive |
| [LeCun et al. 1998] | Y. LeCun, L. Bottou, G. B. Orr and K.-R. Müller, "Efficient BackProp," in *Neural Networks: Tricks of the Trade*, LNCS 1524, Springer, 1998. | input standardization, weight scaling 1/√fan-in |
| [Nair & Hinton 2010] | V. Nair and G. E. Hinton, "Rectified linear units improve restricted Boltzmann machines," *ICML*, 2010. | ReLU |
| [Bengio 2012] | Y. Bengio, "Practical recommendations for gradient-based training of deep architectures," in *Neural Networks: Tricks of the Trade* (2nd ed.), Springer, 2012. arXiv:1206.5533. | gradient checking with finite differences, mini-batches |

### Language modelling and optimization (chapter 3)

| Key | Reference | Used for |
|---|---|---|
| [Shannon 1951] | C. E. Shannon, "Prediction and entropy of printed English," *Bell System Technical Journal*, 30(1), 50–64, 1951. | next-character prediction, entropy / perplexity of text |
| [Bengio et al. 2003] | Y. Bengio, R. Ducharme, P. Vincent and C. Jauvin, "A neural probabilistic language model," *Journal of Machine Learning Research*, 3, 1137–1155, 2003. | embeddings + MLP language model (`CharMLP`) |
| [Kingma & Ba 2015] | D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," *ICLR*, 2015. arXiv:1412.6980. | Adam, bias correction |
| [Loshchilov & Hutter 2019] | I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," *ICLR*, 2019. arXiv:1711.05101. | AdamW |
| [Loshchilov & Hutter 2017] | I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," *ICLR*, 2017. arXiv:1608.03983. | cosine learning-rate schedule |
| [Pascanu et al. 2013] | R. Pascanu, T. Mikolov and Y. Bengio, "On the difficulty of training recurrent neural networks," *ICML*, 2013. arXiv:1211.5063. | gradient-norm clipping |
| [Sennrich et al. 2016] | R. Sennrich, B. Haddow and A. Birch, "Neural machine translation of rare words with subword units," *ACL*, 2016. arXiv:1508.07909. | BPE tokenizer (`BpeTokenizer`, `--tokenizer bpe`) |
| [Hinton et al. 2015] | G. Hinton, O. Vinyals and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015. | softmax temperature |
| [Fan et al. 2018] | A. Fan, M. Lewis and Y. Dauphin, "Hierarchical neural story generation," *ACL*, 2018. arXiv:1805.04833. | top-k sampling |
| [Holtzman et al. 2020] | A. Holtzman, J. Buys, L. Du, M. Forbes and Y. Choi, "The curious case of neural text degeneration," *ICLR*, 2020. arXiv:1904.09751. | effect of sampling strategies on generated text; nucleus (top-p) sampling |
| [Keskar et al. 2019] | N. S. Keskar, B. McCann, L. R. Varshney, C. Xiong and R. Socher, "CTRL: A conditional transformer language model for controllable generation," arXiv:1909.05858, 2019. | repetition penalty (`repetition_penalty`, section 3.7) |
| [Paulus et al. 2018] | R. Paulus, C. Xiong and R. Socher, "A deep reinforced model for abstractive summarization," *ICLR*, 2018. arXiv:1705.04304. | no repeated n-gram at decoding time (`no_repeat_ngram`, section 3.7) |
| [Popović 2015] | M. Popović, "chrF: character n-gram F-score for automatic MT evaluation," *Proc. 10th Workshop on Statistical Machine Translation (WMT)*, 2015. | chrF of the answers in chapter 6.26 (`tools/answer_quality.py`) |
| [Srivastava et al. 2014] | N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *JMLR*, 15, 1929–1958, 2014. | dropout (`--dropout`, off by default; see patent P2) |

### Transformers and GPT (chapter 4)

| Key | Reference | Used for |
|---|---|---|
| [Bahdanau et al. 2015] | D. Bahdanau, K. Cho and Y. Bengio, "Neural machine translation by jointly learning to align and translate," *ICLR*, 2015. arXiv:1409.0473. | attention mechanism |
| [Vaswani et al. 2017] | A. Vaswani et al., "Attention is all you need," *NeurIPS*, 2017. arXiv:1706.03762. | scaled dot-product attention, multi-head attention, transformer block (see patent P1) |
| [Ba et al. 2016] | J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer normalization," arXiv:1607.06450, 2016. | LayerNorm |
| [He et al. 2016] | K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016. arXiv:1512.03385. | residual connections |
| [Hendrycks & Gimpel 2016] | D. Hendrycks and K. Gimpel, "Gaussian error linear units (GELUs)," arXiv:1606.08415, 2016. | GELU and its tanh approximation |
| [Xiong et al. 2020] | R. Xiong et al., "On layer normalization in the transformer architecture," *ICML*, 2020. arXiv:2002.04745. | pre-LN block placement |
| [Radford et al. 2018] | A. Radford, K. Narasimhan, T. Salimans and I. Sutskever, "Improving language understanding by generative pre-training," OpenAI technical report, 2018. | decoder-only GPT |
| [Radford et al. 2019] | A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever, "Language models are unsupervised multitask learners," OpenAI technical report, 2019. | GPT-2: pre-LN, initialization scaled by 1/√(2L), model sizes |
| [Brown et al. 2020] | T. B. Brown et al., "Language models are few-shot learners," *NeurIPS*, 2020. arXiv:2005.14165. | GPT-3 training hyper-parameters (Adam β₂ = 0.95, weight decay 0.1) |
| [Press & Wolf 2017] | O. Press and L. Wolf, "Using the output embedding to improve language models," *EACL*, 2017. arXiv:1608.05859. | weight tying (`--tie-weights`) |
| [Su et al. 2021] | J. Su et al., "RoFormer: Enhanced transformer with rotary position embedding," arXiv:2104.09864, 2021. | RoPE (`--rope`), sliding KV cache |
| [Beltagy et al. 2020] | I. Beltagy, M. E. Peters and A. Cohan, "Longformer: The long-document transformer," arXiv:2004.05150, 2020. | sliding-window attention (behaviour of the RoPE sliding cache with several layers) |
| [Kaplan et al. 2020] | J. Kaplan et al., "Scaling laws for neural language models," arXiv:2001.08361, 2020. | ≈ 6 × parameters × tokens training FLOPs, joint scaling of data and model |
| [Hoffmann et al. 2022] | J. Hoffmann et al., "Training compute-optimal large language models," arXiv:2203.15556, 2022. | data must grow with model size |
| [Ouyang et al. 2022] | L. Ouyang et al., "Training language models to follow instructions with human feedback," *NeurIPS*, 2022. arXiv:2203.02155. | supervised fine-tuning on conversations, loss on the answers (`gpt_train --chat`, section 4.19) |
| [Rafailov et al. 2023] | R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning and C. Finn, "Direct preference optimization: Your language model is secretly a reward model," *NeurIPS*, 2023. arXiv:2305.18290. | DPO loss and its derivation (`DpoLoss`, `dpo_train`, section 4.20) |
| [Pal et al. 2024] | A. Pal, D. Karkhanis, S. Dooley, M. Roberts, S. Naidu and C. White, "Smaug: Fixing failure modes of preference optimisation with DPO-Positive," arXiv:2402.13228, 2024. | the chosen likelihood falls under DPO when the answers differ in few tokens (chapter 6.27) |
| [Pang et al. 2024] | R. Y. Pang, W. Yuan, K. Cho, H. He, S. Sukhbaatar and J. Weston, "Iterative reasoning preference optimization," arXiv:2404.19733, 2024. | DPO plus the cross-entropy of the chosen answer (`--sft-weight`) |
| [Cobbe et al. 2021] | K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse and J. Schulman, "Training verifiers to solve math word problems," arXiv:2110.14168, 2021. | calculator annotations `<<expr=value>>` in answers, computed during generation (`lm_chat --calculator`, chapter 6.40) |

### Numerical methods used in the implementation

| Key | Reference | Used for |
|---|---|---|
| [Matsumoto & Nishimura 1998] | M. Matsumoto and T. Nishimura, "Mersenne Twister: A 623-dimensionally equidistributed uniform pseudo-random number generator," *ACM TOMACS*, 8(1), 3–30, 1998. | basis of `std::mt19937_64` used by `nn::Rng` |
| [Nishimura 2000] | T. Nishimura, "Tables of 64-bit Mersenne twisters," *ACM TOMACS*, 10(4), 348–357, 2000. | the 64-bit variant |
| [Box & Muller 1958] | G. E. P. Box and M. E. Muller, "A note on the generation of random normal deviates," *Annals of Mathematical Statistics*, 29(2), 610–611, 1958. | normal sampling in `nn::Rng::normal` |
| [Durstenfeld 1964] | R. Durstenfeld, "Algorithm 235: Random permutation," *Communications of the ACM*, 7(7), 420, 1964. | Fisher–Yates shuffle in `shuffled_indices` |
| [Micikevicius et al. 2018] | P. Micikevicius et al., "Mixed precision training," *ICLR*, 2018, arXiv:1710.03740. | `--precision`: float master weights, 16-bit products with float sums, dynamic loss scaling (`LossScaler`, chapter 2.8.2) |
| [Eldan and Li 2023] | R. Eldan and Y. Li, "TinyStories: How small can language models be and still speak coherent English?," arXiv:2305.07759, 2023. | Corpus of simple stories for the base model trained from scratch (chapter 6.31) |
| [Kalamkar et al. 2019] | D. Kalamkar et al., "A study of BFLOAT16 for deep learning training," arXiv:1905.12322, 2019. | the bf16 format and its rounding (chapter 2.8.2) |

---

## 9.2 Standards and specifications

| Key | Reference | Used for |
|---|---|---|
| [ISO C++17] | ISO/IEC 14882:2017, *Programming languages — C++*. | language standard; exact specification of `std::mt19937_64` |
| [OpenMP 2.0] | OpenMP Architecture Review Board, *OpenMP C and C++ Application Program Interface*, Version 2.0, March 2002. | the OpenMP level supported by MSVC (signed loop variables, no `collapse`) |
| [RFC 8259] | T. Bray (ed.), "The JavaScript Object Notation (JSON) Data Interchange Format," RFC 8259, IETF, 2017. | JSON Lines chat files (`nn/data/json.h`), `\uXXXX` escapes and surrogate pairs |
| [RFC 3629] | F. Yergeau, "UTF-8, a transformation format of ISO 10646," RFC 3629, IETF, 2003. | UTF-8 decoding in `CharTokenizer` |
| [UAX #15] | Unicode Standard Annex #15, *Unicode Normalization Forms* (Unicode 15.0.0), https://www.unicode.org/reports/tr15/ | NFKC normalization of the KoGPT2 tokenizer (`nfkc()`, table generated by `tools/gen_nfkc.py`) |
| [IEEE 754] | IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*. | float32 / float64 arithmetic and checkpoint encoding; binary16 (fp16) and round to nearest, ties to even (chapter 2.8.2) |
| [ONNX] | *Open Neural Network Exchange Intermediate Representation* and operator set 13, https://github.com/onnx/onnx (Apache 2.0) | files of `mlp_train --onnx` (chapter 5.4); field numbers from `onnx.proto`, no code copied |
| [Protocol Buffers] | *Protocol Buffers Encoding*, https://protobuf.dev/programming-guides/encoding/ | the encoding of ONNX files, written by `src/onnx_export.cpp` |

---

## 9.3 Software and related projects

| Key | Reference | Relationship to this repository |
|---|---|---|
| [llm.c] | A. Karpathy, *llm.c*, https://github.com/karpathy/llm.c | inspiration for explicit, hand-written forward/backward passes of GPT-2 in plain C; no code copied |
| [nanoGPT] | A. Karpathy, *nanoGPT*, https://github.com/karpathy/nanoGPT | reference for GPT training-loop conventions (warmup + cosine, AdamW groups); no code copied |
| [char-rnn] | A. Karpathy, *char-rnn* (MIT License), https://github.com/karpathy/char-rnn | origin of the tiny-shakespeare text suggested in chapter 5 (not bundled) |
| [SentencePiece] | T. Kudo and J. Richardson, SentencePiece (Apache 2.0), https://github.com/google/sentencepiece; arXiv:1808.06226 | origin of the `▁` word marker used by KoGPT2's vocabulary (section 3.3); no code used |
| [Hugging Face tokenizers, transformers] | Hugging Face (Apache 2.0), https://github.com/huggingface/tokenizers, https://github.com/huggingface/transformers | reference outputs only (`tools/*_reference.py`); not linked or bundled |
| [GPT-2 weights] | OpenAI, https://huggingface.co/openai-community/gpt2, modified MIT licence | imported by `gpt2_import` (chapter 6.18); downloaded by the user, not bundled |
| [KoGPT2] | SK Telecom, skt/kogpt2-base-v2, https://github.com/SKT-AI/KoGPT2, **CC BY-NC-SA 4.0** | imported by `gpt2_import` (chapters 3.3, 6.25); downloaded by the user, not bundled. Non-commercial; models fine-tuned from it carry the same licence |
| [Mermaid] | Mermaid (MIT License), https://mermaid.js.org | diagram syntax used in chapter 8 (rendered by GitHub) |
| [CMake] | Kitware, CMake (BSD 3-Clause), https://cmake.org | build system |
| [Coverity Scan] | https://scan.coverity.com | static analysis service used by `.github/workflows/coverity.yml` |
| [GitHub Actions] | https://docs.github.com/actions | CI service used by `.github/workflows/ci.yml` |

---

## 9.4 Data sets

| Data | Source and license | Notes |
|---|---|---|
| `data/iris.dat` | R. A. Fisher, "The use of multiple measurements in taxonomic problems," *Annals of Eugenics*, 7(2), 179–188, 1936. Distributed by the UCI Machine Learning Repository as Fisher, R. (1936). *Iris* [Dataset]. https://doi.org/10.24432/C56C76, under **CC BY 4.0**. | Attribution is given here. The file was part of the original repository, re-formatted as `id inputs one-hot-outputs`. |
| `data/twoclass.dat`, `data/cross.dat` | Part of the original NN_Analysis repository. | Origin not documented in the original repository. *TODO: confirm provenance with the original author.* |
| `data/sample.txt` | Original text written for this project ("The Little Book of Learning Machines"). | Covered by the repository license. |
| databricks-dolly-15k (optional, not bundled) | Databricks, https://huggingface.co/datasets/databricks/databricks-dolly-15k, **CC BY-SA 3.0** (some answers draw on Wikipedia, also CC BY-SA 3.0). | Downloaded (13,085,339 bytes) for the SFT experiment of chapter 6.23 and converted by `tools/dolly_to_chat.py`; not committed. Results derived from it are attributed in 6.23. |
| databricks-dolly-15k-ko (optional, not bundled) | nlpai-lab, https://huggingface.co/datasets/nlpai-lab/databricks-dolly-15k-ko, Korean translation of databricks-dolly-15k by the DeepL API, **CC BY-SA 3.0**; gated (access after accepting the dataset's conditions). | Downloaded by the owner (15,212,862 bytes) for chapter 6.24; not committed. |
| TinyStories V2 (optional, not bundled) | R. Eldan and Y. Li, https://huggingface.co/datasets/roneneldan/TinyStories, stories generated with GPT-4, **CDLA-Sharing-1.0**. | `TinyStoriesV2-GPT4-train.txt` (2,227,753,162 bytes) and `-valid.txt` (22,502,601 bytes) downloaded for chapter 6.31, SHA-256 checked against the dataset; not committed. CDLA-Sharing allows training on the data; a shared copy of the data must keep the licence. |
| tiny-shakespeare (optional, not bundled) | Works of William Shakespeare (public domain); file distributed with [char-rnn] under the MIT License. | Downloaded (1,115,394 bytes) for the experiments in chapter 6.9; not committed to the repository. |

---

## 9.5 Patents

Implementing published algorithms is a common practice in research and education, but some of the techniques used or planned here are covered by granted patents. The two most relevant ones are listed below. The bibliographic data was taken from the Google Patents pages linked below, which show the legal status as of December 2026.

| Key | Patent | Assignee | Priority / grant | Status shown | Relation to this repository |
|---|---|---|---|---|---|
| **P1** | **US 10,452,978 B2**, "Attention-based sequence transduction neural networks." Inventors: N. M. Shazeer, A. N. Gomez, L. M. Kaiser, J. D. Uszkoreit, L. O. Jones, N. J. Parmar, I. Polosukhin, A. T. Vaswani. https://patents.google.com/patent/US10452978B2/en | Google LLC | priority 2017-05-23, granted 2019-10-22 | Active, anticipated expiration 2038-05-23 | The patent family of [Vaswani et al. 2017]. Stage 5 (`CausalSelfAttention`, `TransformerBlock`, `MiniGPT`) implements self-attention-based neural networks. |
| **P2** | **US 9,406,017 B2**, "System and method for addressing overfitting in a neural network." Inventors: G. E. Hinton, A. Krizhevsky, I. Sutskever, N. Srivastava. https://patents.google.com/patent/US9406017B2/en | Google LLC; DNNresearch Inc (current assignees) | priority 2012-12-24, granted 2016-08-02 | Active, expires 2034-09-03 | Covers dropout ([Srivastava et al. 2014]). Dropout is implemented here for education (`Dropout` layer, `gpt_train --dropout`) and is **off by default**. |

Notes:
- The claims of a patent, not its title, define its scope. Whether a given implementation falls under the claims is a legal question that this document does not answer.
- The patents are U.S. patents. Related applications may exist in other jurisdictions.
- The other methods used here (back-propagation, momentum, softmax cross-entropy, Adam/AdamW, LayerNorm, residual connections, GELU, character-level language models) are documented in the academic literature listed in 9.1. *TODO: a professional freedom-to-operate search is required before any commercial use. No such search was performed for this project.*

---

## 9.6 Licensing of this repository

| Item | License / status |
|---|---|
| Source code (original and new) | **GNU General Public License v3.0**. See [LICENSE](../LICENSE). Derived works must also be distributed under GPL-3.0. |
| Original classic code | © Young ho Kim, as stated in the file headers of `classic/include/nn_classic/`; same license as the repository |
| Documentation and figures in `docs/` | Distributed with the repository under the same license |
| Third-party code | None is vendored or linked. OpenMP runtimes come from the user's compiler toolchain under their own licenses. |
| Generated checkpoints (`*.ckpt`) | Produced by the user's own training runs and not stored in the repository |
