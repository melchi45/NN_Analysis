#!/usr/bin/env python3
"""Plot the attention maps written by `lm_generate --attention-out`.

usage:
  python tools/plot_attention.py attention.json attention.png [--layers 0,3] [--heads 0,1,2,3]

One heatmap per (layer, head): row t is the query position, column s the
key position; the colour is the attention weight (each row sums to 1, and
the upper triangle is 0 because of the causal mask).

Requires matplotlib (pip install matplotlib). This script is an optional
helper; the C++ project does not depend on Python.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def label(tok):
    """Make whitespace visible in the axis labels."""
    return tok.replace(" ", "␣").replace("\n", "↵") or "∅"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_file")
    ap.add_argument("png_file")
    ap.add_argument("--layers", help="comma separated layer indices (default: all)")
    ap.add_argument("--heads", help="comma separated head indices (default: all)")
    args = ap.parse_args()

    data = json.load(open(args.json_file, encoding="utf-8"))
    att = data["attention"]
    toks = [label(t) for t in data["tokens"]]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(len(att)))
    heads = [int(x) for x in args.heads.split(",")] if args.heads else list(range(len(att[0])))

    n = len(toks)
    cell = max(2.2, 0.16 * n)
    fig, axes = plt.subplots(len(layers), len(heads), figsize=(cell * len(heads), cell * len(layers)),
                             squeeze=False, dpi=120)
    for r, l in enumerate(layers):
        for c, h in enumerate(heads):
            ax = axes[r][c]
            ax.imshow(att[l][h], cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_title(f"layer {l}, head {h}", fontsize=9)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(toks, fontsize=6, rotation=90)
            ax.set_yticklabels(toks, fontsize=6)
            ax.tick_params(length=0)
    fig.supxlabel("key position s (attended to)", fontsize=9)
    fig.supylabel("query position t", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.png_file)
    print(f"wrote {args.png_file}")


if __name__ == "__main__":
    main()
