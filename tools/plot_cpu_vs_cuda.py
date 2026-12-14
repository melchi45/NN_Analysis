"""CPU vs. CUDA comparison plots for chapter 6.12 of docs/06_results.md.

Reads the CSV logs written by tools/run_cpu_vs_cuda.ps1 (one per setting and
mode) and draws

  cpu_vs_cuda_curves.png  learning curves per setting: against the step
                          (CPU and GPU should overlap) and against wall-clock
                          time (the GPU should get there sooner)
  cpu_vs_cuda_time.png    wall-clock time of each whole run, per setting

and prints a Markdown summary table (final metric, largest difference from
the CPU run, time, speed-up).

    python tools/plot_cpu_vs_cuda.py build-cuda/cpu_vs_cuda docs/images

Only matplotlib is needed (no numpy / pandas).
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-3 of the validated default palette (blue, orange, aqua),
# each with its own line style so identity never depends on color alone.
MODES = [
    ("cpu", "CPU (NN_CUDA=0)", "#257de0", "-"),
    ("cuda", "CUDA, default threshold 2^22", "#f47230", "--"),
    ("cuda_all", "CUDA, every product (NN_CUDA_MIN_WORK=0)", "#00b894", ":"),
]
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"

# name, title, x column, y column, y label
SETTINGS = [
    ("iris_mlp", "6.1 iris MLP 4-16-3 (ReLU, CE, AdamW)", "epoch", "accuracy", "training accuracy"),
    ("charlm", "6.3 character MLP LM (63k params, sample.txt)", "step", "val_loss", "validation loss"),
    ("gpt_sample", "6.4 mini GPT L4 C64 (210k params, sample.txt)", "step", "val_loss", "validation loss"),
    ("gpt_shakespeare", "6.9 GPT L4 C128 T128 (826k params, tiny-shakespeare)", "step", "val_loss",
     "validation loss"),
]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]} if rows else {}


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def fmt_time(t):
    return f"{t * 1000:.0f} ms" if t < 1 else f"{t:.1f} s"


def fmt_speedup(s):
    return f"{s:.2f}x" if s < 0.95 else f"{s:.1f}x"


# vertical offset (points) of the end-of-curve time labels, so they do not overlap
LABEL_DY = {"cpu": -11, "cuda": 3, "cuda_all": 13}


def load(src):
    data = {}
    for name, *_ in SETTINGS:
        for mode, *_ in MODES:
            p = os.path.join(src, f"{name}_{mode}.csv")
            if os.path.exists(p):
                data[(name, mode)] = read_csv(p)
    return data


def plot_curves(data, out):
    settings = [s for s in SETTINGS if (s[0], "cpu") in data]
    fig, axes = plt.subplots(len(settings), 2, figsize=(11, 3.0 * len(settings)), squeeze=False)
    for row, (name, title, xcol, ycol, ylabel) in enumerate(settings):
        for col, (xkey, xlabel) in enumerate([(xcol, xcol), ("elapsed_s", "wall-clock time (s)")]):
            ax = axes[row][col]
            for mode, label, color, ls in MODES:
                d = data.get((name, mode))
                if not d:
                    continue
                ax.plot(d[xkey], d[ycol], color=color, linestyle=ls, linewidth=2, label=label)
                if col == 1:  # direct label at the end of each time curve
                    ax.annotate(fmt_time(d[xkey][-1]), (d[xkey][-1], d[ycol][-1]), textcoords="offset points",
                                xytext=(4, LABEL_DY[mode]), fontsize=7.5, color=TEXT)
            style_axes(ax)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(title if col == 0 else "same runs against time", fontsize=9.5, color=TEXT, loc="left")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_times(data, out):
    settings = [s for s in SETTINGS if (s[0], "cpu") in data]
    fig, axes = plt.subplots(1, len(settings), figsize=(3.0 * len(settings), 2.8), squeeze=False)
    for i, (name, title, *_rest) in enumerate(settings):
        ax = axes[0][i]
        cpu_t = data[(name, "cpu")]["elapsed_s"][-1]
        rows = [(label, color, data[(name, m)]["elapsed_s"][-1]) for m, label, color, _ in MODES if (name, m) in data]
        ys = list(range(len(rows)))[::-1]
        ax.barh(ys, [t for _, _, t in rows], color=[c for _, c, _ in rows], height=0.6, edgecolor="white",
                linewidth=2)
        for y, (_, _, t) in zip(ys, rows):
            ax.text(t, y, f" {fmt_time(t)}  ({fmt_speedup(cpu_t / t)})", va="center", fontsize=7.5, color=TEXT)
        ax.set_yticks(ys)
        ax.set_yticklabels(["CPU", "CUDA", "CUDA all"][: len(rows)], fontsize=8)
        ax.set_xlim(0, max(t for _, _, t in rows) * 1.7)
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("time for the whole run (s)", fontsize=8)
        ax.set_title(title.split(" (")[0], fontsize=9, color=TEXT, loc="left")
    fig.suptitle("Wall-clock time per run (speed-up vs. CPU in brackets; shorter is better)", fontsize=10,
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def summary(data):
    print("| Setting | Mode | Final | Largest difference from CPU | Time | Speed-up |")
    print("|---|---|---|---|---|---|")
    for name, title, _x, ycol, ylabel in SETTINGS:
        cpu = data.get((name, "cpu"))
        if not cpu:
            continue
        for mode, label, *_ in MODES:
            d = data.get((name, mode))
            if not d:
                continue
            n = min(len(d[ycol]), len(cpu[ycol]))
            diff = max(abs(a - b) for a, b in zip(d[ycol][:n], cpu[ycol][:n]))
            t = d["elapsed_s"][-1]
            speedup = cpu["elapsed_s"][-1] / t
            short = title.split(" (")[0]
            print(f"| {short} | {label} | {ylabel} {d[ycol][-1]:.4f} | {diff:.2g} | {fmt_time(t)} | "
                  f"{fmt_speedup(speedup)} |")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    data = load(src)
    if not data:
        sys.exit(f"no CSV logs in {src}")
    os.makedirs(dst, exist_ok=True)
    plot_curves(data, os.path.join(dst, "cpu_vs_cuda_curves.png"))
    plot_times(data, os.path.join(dst, "cpu_vs_cuda_time.png"))
    summary(data)


if __name__ == "__main__":
    main()
