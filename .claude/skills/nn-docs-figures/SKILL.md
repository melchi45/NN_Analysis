---
name: nn-docs-figures
description: Edit NN_Analysis documentation and its figures, and keep the published theory guide in step with it. Use when changing docs/*.md, README.md or ROADMAP.md, adding or regenerating a figure in docs/images, adding a Mermaid diagram to chapter 8, or updating the theory guide artifact.
---

# Documentation, figures and the theory guide

## Conventions

- Repository documentation is in **English** (chapters `docs/01`–`docs/09`, README, ROADMAP). Explanations to the user in chat follow the user's own instructions.
- A feature PR updates its chapters in the same PR: usage (5), results (6), diagrams (8), and the README feature table. Finished work is listed in `ROADMAP.md`, not in the README. The README section "How it works, in pictures" explains the program to readers without any background: keep its diagrams true to the code and its words plain. Keep `ROADMAP.md` "Where it stands" true when a milestone lands.
- Sources go in footnotes where a method is introduced; the full list lives in chapter 9.
- Results in chapter 6 always state their setup (OS, compiler, threads, GPU).

## Figures in docs/images

Figures are generated, never edited by hand:

| Figure | Generator |
|---|---|
| `neuron_to_matrix.svg`, `neuron_to_matrix_anim.svg` (chapter 2.2.1) | `py -3 tools/make_neuron_matrix_svg.py` |
| `cpu_vs_cuda_curves.png`, `cpu_vs_cuda_time.png` (6.12) | `py -3 tools/plot_cpu_vs_cuda.py` |
| `attention_map.png` (6.10) | `py -3 tools/plot_attention.py att.json docs/images/attention_map.png --layers 0,3` |

Animated SVGs use CSS keyframes only (no JavaScript, no SMIL), so they play inside `<img>` in GitHub's Markdown view; give them a white background rect and a `prefers-reduced-motion` rule.

**Checking an animated SVG.** Open it in the built-in browser (`file:///E:/workspace/NN_Analysis/docs/images/...`). Screenshots of paused animations can be stale, so for each time t: set every `document.getAnimations()` to `currentTime = t`, copy each group's computed opacity into an inline style with `animation: none`, wait about 0.5 s, then take the screenshot. Also read the computed opacities as numbers; they are the reliable check.

## Mermaid in chapter 8

Add a row to the table at the top of chapter 8, put the section before "### Sources", and follow it with a "How to read it." paragraph. Validate the code with the Mermaid validation tool before committing.

## The theory guide

[NN_Analysis theory guide: from back-propagation to a mini GPT](https://claude.ai/artifact/6kuqpnDAXxmGL9YDNPNzun) is a Claude Docs artifact (slug `2e9f3d85-9777-41ec-961a-3a9299e83641`, one tab, body node `1cd4f8be-1857`) that mirrors chapters 1–9 as study material. The README links it.

- Edit it with the docs connector, not the artifact publishing tools: read the outline, insert after a block id, fill pending blocks one section at a time.
- Widgets there are React modules with `claude.Visualize` rules (`topic.diagram`, `topic.charts`): every typed label carries a `data-claude-text-id`; colours are `var(--cds-...)` tokens; interactive animations use `React.useState` and `setTimeout`, as the existing chapter 2 widgets do. Check each new widget with a screenshot read.
- The doc accepts suggestions; new sections the user asked for are saved directly.
- When a chapter changes in a way a reader of the guide would need (a new derivation, a changed result), update the matching guide chapter in the same piece of work.
