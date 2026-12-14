#!/usr/bin/env python3
"""Draw the chapter 2.2.1 figures: one cell of Y = X W^T is one neuron on one sample.

Writes two SVG files from the same layout:
  docs/images/neuron_to_matrix.svg       static: sample 1 through neuron 1, with a key
  docs/images/neuron_to_matrix_anim.svg  animated: the four cells filled one by one
                                          (CSS keyframes only, so it also plays inside
                                          an <img> on GitHub; no JavaScript)

Usage: python tools/make_neuron_matrix_svg.py [output_dir]
"""
import sys
from pathlib import Path

# Illustrative layer: 3 inputs, 2 neurons, 2 samples, no bias.
X = [[1, 2, 0], [0, 1, 3]]            # X[n][i]: sample n, input i
W = [[0.5, -1, 2], [1, 0.5, -0.5]]    # W[o][i]: neuron o, input i (Linear::weight is [out, in])
STEPS = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (sample, neuron) in the order chapter 1 visits them


def y(n, o):
    return sum(W[o][i] * X[n][i] for i in range(3))


def fmt(v):
    v = round(v, 2)
    s = str(int(v)) if v == int(v) else str(v)
    return s.replace("-", "−")


SUB = ["₁", "₂", "₃"]
INK, QUIET, EDGE, GRID, MUTED = "#1f1f1f", "#5f5e5a", "#888780", "#d3d1c7", "#f1efe8"
C_S, C_W, C_Y = "#D85A30", "#378ADD", "#1D9E75"   # sample, weights (neuron), output
IY, OY, CELL = [124, 194, 264], [159, 229], 40
X0, W0, Y0 = (360, 140), (520, 120), (640, 140)   # top-left corner of each matrix


def head(h, title, subtitle, extra_style=""):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {h}" width="760" height="{h}" '
        f'role="img" aria-label="{title}" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="13">\n'
        f"<style>text{{fill:{INK}}} .q{{fill:{QUIET};font-size:11.5px}} .b{{font-weight:600}}{extra_style}</style>\n"
        f'<rect width="760" height="{h}" fill="#ffffff"/>\n'
        f'<text x="24" y="30" class="b" font-size="15">{title}</text>\n'
        f'<text x="24" y="50" class="q">{subtitle}</text>\n'
        f'<text x="24" y="90" class="b">Chapter 1: neurons and links</text>\n'
        f'<text x="360" y="90" class="b">Chapter 2: Y = XWᵀ</text>\n'
    )


def cell(x, yy, txt, col=None, cls=""):
    fill, op, stroke = (col, 0.22, col) if col else (MUTED, 1, "none")
    c = f' class="{cls}"' if cls else ""
    return (
        f'<g{c}><rect x="{x}" y="{yy}" width="{CELL - 4}" height="{CELL - 4}" rx="4" fill="{fill}" '
        f'fill-opacity="{op}" stroke="{stroke}" stroke-width="1.5"/>'
        f'<text x="{x + (CELL - 4) / 2}" y="{yy + 23}" text-anchor="middle">{txt}</text></g>\n'
    )


def base(show_y):
    """Everything that does not change: faint links, empty circles, X and W^T, labels."""
    s = []
    for o in range(2):
        for i in range(3):
            s.append(f'<line x1="88" y1="{IY[i]}" x2="208" y2="{OY[o]}" stroke="{EDGE}" stroke-opacity="0.4"/>\n')
    for i in range(3):
        s.append(f'<circle cx="70" cy="{IY[i]}" r="18" fill="#ffffff" stroke="{EDGE}" stroke-width="1.25"/>\n')
        s.append(f'<text x="40" y="{IY[i] + 4}" text-anchor="end" class="q">x{SUB[i]}</text>\n')
    for o in range(2):
        s.append(f'<circle cx="230" cy="{OY[o]}" r="22" fill="#ffffff" stroke="{EDGE}" stroke-width="1.25"/>\n')
        s.append(f'<text x="262" y="{OY[o] + 4}">neuron {o + 1}</text>\n')
    s.append(f'<text x="420" y="128" text-anchor="middle" class="q">X (sample × input)</text>\n')
    s.append(f'<text x="558" y="108" text-anchor="middle" class="q">Wᵀ (input × neuron)</text>\n')
    s.append(f'<text x="678" y="128" text-anchor="middle" class="q">Y (sample × neuron)</text>\n')
    s.append('<text x="500" y="184" text-anchor="middle" font-size="15">×</text>\n')
    s.append('<text x="620" y="184" text-anchor="middle" font-size="15">=</text>\n')
    for n in range(2):
        for i in range(3):
            s.append(cell(X0[0] + i * CELL, X0[1] + n * CELL, fmt(X[n][i])))
    for i in range(3):
        for o in range(2):
            s.append(cell(W0[0] + o * CELL, W0[1] + i * CELL, fmt(W[o][i])))
    for n in range(2):
        for o in range(2):
            s.append(cell(Y0[0] + o * CELL, Y0[1] + n * CELL, fmt(y(n, o)) if show_y else ""))
    return "".join(s)


def highlight(n, o):
    """The overlay for one (sample, neuron) pair: what lights up in both pictures."""
    s = []
    for i in range(3):
        w = 1 + 1.5 * abs(W[o][i])
        s.append(f'<line x1="88" y1="{IY[i]}" x2="208" y2="{OY[o]}" stroke="{C_W}" stroke-width="{w}"/>\n')
    for i in range(3):
        s.append(f'<circle cx="70" cy="{IY[i]}" r="18" fill="{C_S}" fill-opacity="0.22" stroke="{C_S}" stroke-width="1.5"/>\n')
        s.append(f'<text x="70" y="{IY[i] + 4.5}" text-anchor="middle">{fmt(X[n][i])}</text>\n')
    s.append(f'<circle cx="230" cy="{OY[o]}" r="22" fill="#ffffff"/>\n')
    s.append(f'<circle cx="230" cy="{OY[o]}" r="22" fill="{C_Y}" fill-opacity="0.22" stroke="{C_Y}" stroke-width="2"/>\n')
    s.append(f'<text x="230" y="{OY[o] + 4.5}" text-anchor="middle" class="b">{fmt(y(n, o))}</text>\n')
    for i in range(3):
        s.append(cell(X0[0] + i * CELL, X0[1] + n * CELL, fmt(X[n][i]), C_S))
        s.append(cell(W0[0] + o * CELL, W0[1] + i * CELL, fmt(W[o][i]), C_W))
    s.append(cell(Y0[0] + o * CELL, Y0[1] + n * CELL, fmt(y(n, o)), C_Y))
    return "".join(s)


def equations(n, o, y1, y2):
    terms = " + ".join(f"{fmt(W[o][i])}·{fmt(X[n][i])}" for i in range(3))
    return (
        f'<text x="24" y="{y1}">Chapter 1: z = Σᵢ w{SUB[o]}ᵢ·xᵢ = {terms} = {fmt(y(n, o))}</text>\n'
        f'<text x="24" y="{y2}" class="q" font-size="13">Chapter 2: Y[{n + 1}, {o + 1}] = (row {n + 1} of X) · '
        f"(column {o + 1} of Wᵀ) = {fmt(y(n, o))}</text>\n"
    )


def static_svg():
    title = "One cell of Y = XWᵀ is one neuron computing on one sample"
    sub = "3 inputs, 2 neurons, 2 samples, no bias; illustrative numbers. Highlighted: sample 1 through neuron 1"
    key = [
        (C_S, "Row 1 of X = sample 1 on the inputs: (x₁, x₂, x₃) = (1, 2, 0)"),
        (C_W, "Column 1 of Wᵀ = row 1 of W = the three links into neuron 1: (0.5, −1, 2)"),
        (C_Y, "Cell (1, 1) of Y = 0.5·1 − 1·2 + 2·0 = −1.5, the weighted sum z of neuron 1"),
    ]
    s = [head(380, title, sub), base(True), highlight(0, 0)]
    for k, (col, words) in enumerate(key):
        yy = 312 + 24 * k
        s.append(f'<rect x="24" y="{yy}" width="14" height="14" rx="3" fill="{col}" fill-opacity="0.22" stroke="{col}"/>\n')
        s.append(f'<text x="48" y="{yy + 11}">{words}</text>\n')
    s.append("</svg>\n")
    return "".join(s)


def anim_svg():
    # Five phases of 2 s: Y empty, then one phase per cell. A filled Y cell stays filled.
    phases, dur = 5, 10
    pct = lambda p: 100 * p / phases
    css = []
    for k in range(1, phases):
        a, b = pct(k), pct(k + 1)
        css.append(
            f"@keyframes on{k}{{0%,{a - 0.01:.2f}%{{opacity:0}}{a:.2f}%,{b - 0.01:.2f}%{{opacity:1}}"
            f"{b:.2f}%,100%{{opacity:0}}}}"
            f" .on{k}{{opacity:0;animation:on{k} {dur}s step-end infinite}}"
            f"@keyframes keep{k}{{0%,{a - 0.01:.2f}%{{opacity:0}}{a:.2f}%,100%{{opacity:1}}}}"
            f" .keep{k}{{opacity:0;animation:keep{k} {dur}s step-end infinite}}"
        )
    css.append(
        f"@keyframes on0{{0%,{pct(1) - 0.01:.2f}%{{opacity:1}}{pct(1):.2f}%,100%{{opacity:0}}}}"
        f" .on0{{animation:on0 {dur}s step-end infinite}}"
        # Reduced motion: hold the first cell, like the static figure.
        "@media (prefers-reduced-motion: reduce){.on0,.on2,.on3,.on4,.keep2,.keep3,.keep4{animation:none;opacity:0}"
        ".on1,.keep1{animation:none;opacity:1}}"
    )
    title = "Each cell of Y lights up exactly one neuron and its links"
    sub = "Same layer as the static figure; the product fills all four cells, chapter 1 visits them one by one (2 s each)"
    s = [head(370, title, sub, " " + " ".join(css)), base(False)]
    for k, (n, o) in enumerate(STEPS, start=1):
        # cells already computed (kept), drawn under the current highlight
        s.append(f'<g class="keep{k}">' + cell(Y0[0] + o * CELL, Y0[1] + n * CELL, fmt(y(n, o)), C_Y).replace(
            'fill-opacity="0.22"', 'fill-opacity="0.1"').replace(f'stroke="{C_Y}"', 'stroke="none"') + "</g>\n")
    for k, (n, o) in enumerate(STEPS, start=1):
        s.append(f'<g class="on{k}">\n{highlight(n, o)}{equations(n, o, 322, 348)}'
                 f'<text x="736" y="90" text-anchor="end" class="q">cell {k} of 4: sample {n + 1}, neuron {o + 1}</text>\n</g>\n')
    s.append('<g class="on0"><text x="24" y="322">Y starts empty: each step pairs one row of X with one column of Wᵀ</text>\n'
             '<text x="736" y="90" text-anchor="end" class="q">Y is empty</text></g>\n')
    s.append("</svg>\n")
    return "".join(s)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "docs" / "images"
    out.mkdir(parents=True, exist_ok=True)
    (out / "neuron_to_matrix.svg").write_text(static_svg(), encoding="utf-8")
    (out / "neuron_to_matrix_anim.svg").write_text(anim_svg(), encoding="utf-8")
    print(f"wrote {out / 'neuron_to_matrix.svg'} and {out / 'neuron_to_matrix_anim.svg'}")


if __name__ == "__main__":
    main()
