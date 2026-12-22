"""Convert KoGPT2 (skt/kogpt2-base-v2) weights to the model.safetensors that
gpt2_import reads.

    py -3 tools/kogpt2_to_safetensors.py external/kogpt2

Reads DIR/pytorch_model.bin with torch.load(weights_only=True), which loads
tensors only and runs no code from the file, and writes DIR/model.safetensors
with the GPT-2 tensors in float32: wte, wpe, h.N.*, ln_f. The attention mask
buffers (attn.bias, attn.masked_bias) and lm_head.weight (tied to wte) are
left out. Needs torch and safetensors.

KoGPT2 is licensed CC BY-NC-SA 4.0 (non-commercial); the files stay outside
this repository (chapter 9.4).
"""
import argparse
import os

import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
a = ap.parse_args()

state = torch.load(os.path.join(a.model_dir, "pytorch_model.bin"), map_location="cpu", weights_only=True)
out = {}
for name, t in state.items():
    n = name[len("transformer."):] if name.startswith("transformer.") else name
    if n == "lm_head.weight" or n.endswith(".attn.bias") or n.endswith(".attn.masked_bias"):
        continue
    out[n] = t.detach().to(torch.float32).contiguous()
if "lm_head.weight" in state and not torch.equal(state["lm_head.weight"].float(), out["wte.weight"]):
    raise SystemExit("lm_head.weight differs from wte.weight: the model is not tied")
save_file(out, os.path.join(a.model_dir, "model.safetensors"))
print(f"wrote {len(out)} tensors, {sum(t.numel() for t in out.values()):,} parameters")
