"""Reference values for the KoGPT2 import, computed with Hugging Face
tokenizers and transformers.

    py -3 tools/kogpt2_reference.py external/kogpt2 TEXT [--ids FILE] [--max-tokens N] [--no-model]

Tokenizes TEXT with DIR/tokenizer.json, prints the token count and the mean
loss over every token after the first, with the windows lm_eval uses. With
--ids FILE, compares the ids with the ones `lm_eval --dump-tokens FILE`
wrote and prints the first difference in context. --no-model skips the loss.
Needs tokenizers, torch and transformers; reads only local files.
"""
import argparse
import math
import sys

from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("text")
ap.add_argument("--ids", default="")
ap.add_argument("--max-tokens", type=int, default=0)
ap.add_argument("--no-model", action="store_true")
a = ap.parse_args()

tok = Tokenizer.from_file(f"{a.model_dir}/tokenizer.json")
text = open(a.text, encoding="utf-8", newline="").read().replace("\r\n", "\n").lstrip("﻿")
enc = tok.encode(text)
ids = enc.ids
print(f"tokens          {len(ids)}")
if a.ids:
    ours = [int(x) for x in open(a.ids) if x.strip()]
    diff = next((i for i, (x, y) in enumerate(zip(ours, ids)) if x != y), None)
    if diff is None and len(ours) == len(ids):
        print("token ids       identical")
    else:
        d = diff if diff is not None else min(len(ours), len(ids))
        print(f"token ids       differ (ours {len(ours)}, reference {len(ids)}, first difference at {d})")
        lo = max(0, d - 5)
        print("  reference:", enc.tokens[lo:d + 5])
        print("  ours ids :", ours[lo:d + 5])
        print("  ref ids  :", ids[lo:d + 5])
if a.no_model:
    sys.exit(0)
if a.max_tokens:
    ids = ids[: a.max_tokens]

import torch  # noqa: E402
from transformers import GPT2LMHeadModel  # noqa: E402

model = GPT2LMHeadModel.from_pretrained(a.model_dir, local_files_only=True).eval()
N = len(ids)
T = min(model.config.n_positions, N - 1)
nll, n, s, scored = 0.0, 0, 0, 1
with torch.no_grad():
    while scored < N:
        st = min(s, N - 1 - T)
        x = torch.tensor([ids[st: st + T]])
        logp = torch.log_softmax(model(x).logits[0].double(), -1)
        for j in range(T):
            t = st + 1 + j
            if t >= scored:
                nll -= logp[j, ids[t]].item()
                n += 1
        scored = st + T + 1
        s += T
print(f"tokens scored   {n}")
print(f"loss            {nll / n:.4f} nats/token")
print(f"perplexity      {math.exp(nll / n):.3f}")
