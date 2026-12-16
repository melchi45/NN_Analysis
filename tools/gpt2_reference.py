"""Reference values for the GPT-2 import, computed with Hugging Face transformers.

    py -3 tools/gpt2_reference.py external/gpt2 data/sample.txt [--max-tokens N] [--ids FILE]

Loads the same model.safetensors / vocab.json / merges.txt (no download),
tokenizes the text, prints the token count and the mean loss over every token
after the first, with the windows lm_eval uses (--stride as in lm_eval). With --ids FILE, compares the token ids with the ones
`lm_eval --dump-tokens FILE` wrote. Needs torch and transformers.
"""
import argparse
import math

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("text")
ap.add_argument("--max-tokens", type=int, default=0)
ap.add_argument("--ids", default="")
ap.add_argument("--stride", type=int, default=0)
a = ap.parse_args()

tok = GPT2TokenizerFast(vocab_file=f"{a.model_dir}/vocab.json", merges_file=f"{a.model_dir}/merges.txt")
text = open(a.text, encoding="utf-8", newline="").read().replace("\r\n", "\n").lstrip("﻿")
ids = tok(text)["input_ids"]
print(f"tokens          {len(ids)}")
if a.ids:
    ours = [int(x) for x in open(a.ids) if x.strip()]
    diff = next((i for i, (x, y) in enumerate(zip(ours, ids)) if x != y), None)
    same = diff is None and len(ours) == len(ids)
    print(f"token ids       {'identical' if same else f'differ (ours {len(ours)}, first difference at {diff})'}")
if a.max_tokens:
    ids = ids[: a.max_tokens]

model = GPT2LMHeadModel.from_pretrained(a.model_dir, local_files_only=True).eval()
# lm_eval's windows (src/models/evaluate.cpp): length T, moved by the stride,
# the last one moved back to end at the last token; each target scored once.
N = len(ids)
T = min(model.config.n_positions, N - 1)
stride = min(a.stride, T) if a.stride > 0 else T
nll, n, s, scored = 0.0, 0, 0, 1
with torch.no_grad():
    while scored < N:
        st = min(s, N - 1 - T)
        x = torch.tensor([ids[st : st + T]])
        logp = torch.log_softmax(model(x).logits[0].double(), -1)
        for j in range(T):
            t = st + 1 + j  # target index
            if t >= scored:
                nll -= logp[j, ids[t]].item()
                n += 1
        scored = st + T + 1
        s += stride
print(f"tokens scored   {n}")
print(f"loss            {nll / n:.4f} nats/token")
print(f"perplexity      {math.exp(nll / n):.3f}")
