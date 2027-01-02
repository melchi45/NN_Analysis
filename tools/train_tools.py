#!/usr/bin/env python3
"""Train GPT-2 and KoGPT2 to choose tools, and compare them with the rules (chapter 11.8).

    python tools/train_tools.py --smoke              everything once with tiny made-up models: minutes, no download, no GPU
    python tools/train_tools.py gpt2 --download      GPT-2 small (fetches 550 MB from Hugging Face)
    python tools/train_tools.py kogpt2 --download    KoGPT2 (fetches 516 MB; needs torch and safetensors once)
    python tools/train_tools.py gpt2 kogpt2          both, one after the other

One command does all steps: weights, checkpoint, training data, training, measurement
on the hand-written requests of eval/, and a report (report.md). A step that is done is
not repeated. Stopped in the middle (Ctrl+C, a restart)? The same command goes on from
the last evaluation.

Needs the programs of this repository, built with CUDA (chapter 5.2), and Python 3.8.
KoGPT2 is licensed CC BY-NC-SA 4.0: not for commercial use, and the same holds for what
is trained from it (chapter 9.3).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ["tool_requests.jsonl", "tool_requests_2.jsonl"]
GOAL_RIGHT, GOAL_NEEDLESS = 0.95, 0.02  # milestone M7, step 4

# window and batch: a Korean character is about 2 to 3 of GPT-2's tokens, and less than one of KoGPT2's
MODELS = {
    "gpt2": {
        "title": "GPT-2 small", "url": "https://huggingface.co/openai-community/gpt2/resolve/main/",
        "files": ["vocab.json", "merges.txt", "model.safetensors"], "block": 256, "batch": 8},
    "kogpt2": {
        "title": "KoGPT2", "url": "https://huggingface.co/skt/kogpt2-base-v2/resolve/main/",
        "files": ["config.json", "tokenizer.json", "pytorch_model.bin"], "block": 128, "batch": 16},
}


class Stop(Exception):
    pass


def say(text):
    print(text, flush=True)


def program(build, name):
    exe = name + (".exe" if os.name == "nt" else "")
    for d in ("bin", os.path.join("bin", "Release"), "Release", ""):
        p = os.path.join(build, d, exe)
        if os.path.isfile(p):
            return p
    raise Stop("{} is not in {}. Build it first (docs/05_usage.md, 5.2), or name the folder with --build.".format(exe, build))


def find_build(given):
    if given:
        return os.path.abspath(given)
    for d in ("build-cuda", "build"):
        if os.path.isdir(os.path.join(ROOT, d)):
            return os.path.join(ROOT, d)
    raise Stop("no folder build-cuda or build here. Build the programs first (docs/05_usage.md, 5.2), or name the folder with --build.")


def has_cuda(build):
    """Whether the programs were built with CUDA and there is a GPU."""
    try:
        with open(os.path.join(build, "CMakeCache.txt"), encoding="utf-8", errors="replace") as f:
            if not re.search(r"^NN_USE_CUDA:BOOL=(ON|1|TRUE|YES)\s*$", f.read(), re.M | re.I):
                return False
        return os.environ.get("NN_CUDA") != "0" and subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.startswith(b"GPU")
    except OSError:
        return False


def run(command, log, show=None, append=False):
    """Runs a program; its output goes to `log`, and the lines that match `show` to the screen."""
    env = dict(os.environ)
    if os.name == "nt" and env.get("CUDA_PATH"):
        env["PATH"] = os.path.join(env["CUDA_PATH"], "bin") + os.pathsep + env["PATH"]
    lines = []
    with open(log, "a" if append else "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(command) + "\n")
        p = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for raw in p.stdout:
                line = raw.decode("utf-8", "replace").rstrip()
                lines.append(line)
                f.write(line + "\n")
                f.flush()
                if show is None or re.search(show, line):
                    say("  " + line.encode("ascii", "replace").decode())
            p.wait()
        except BaseException:
            p.kill()
            p.wait()
            raise
    if p.returncode != 0:
        raise Stop("{} ended with exit code {}. Its output is in {}:\n{}".format(os.path.basename(command[0]), p.returncode, log, "\n".join(lines[-8:])))
    return lines


# ---- weights ----------------------------------------------------------------
def fetch(url, path):
    say("  fetching " + url)
    part = path + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        size, done, shown = int(r.headers.get("Content-Length") or 0), 0, time.time()
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
            done += len(block)
            if time.time() - shown > 10:
                shown = time.time()
                say("    {:.0f} of {:.0f} MB".format(done / 1e6, size / 1e6))
    if size and done != size:
        raise Stop("the download of {} stopped after {} of {} bytes: run the command again".format(url, done, size))
    os.replace(part, path)


def weights(name, folder, download):
    m = MODELS[name]
    final = os.path.join(folder, "model.safetensors")
    need = [f for f in m["files"] if not os.path.isfile(os.path.join(folder, f))]
    if name == "kogpt2" and os.path.isfile(final):  # converted before
        need = [f for f in need if f == "tokenizer.json"]
    if need and not download:
        raise Stop("{} is missing in {}.\nAdd --download to fetch it from {}".format(", ".join(need), folder, m["url"]))
    if need:
        if name == "kogpt2":
            say("  KoGPT2: CC BY-NC-SA 4.0, not for commercial use; a model trained from it has the same licence")
        os.makedirs(folder, exist_ok=True)
        for f in need:
            fetch(m["url"] + f, os.path.join(folder, f))
    if not os.path.isfile(final):
        try:
            import safetensors  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            raise Stop("converting KoGPT2 needs two Python packages, once: {} -m pip install torch safetensors".format(os.path.basename(sys.executable)))
        run([sys.executable, os.path.join(ROOT, "tools", "kogpt2_to_safetensors.py"), folder], os.path.join(folder, "convert.log"))


# ---- tiny stand-ins for --smoke ----------------------------------------------
def tiny(name, folder):
    """A GPT-2 folder with random weights and the real formats: byte-level vocabulary, or the one of KoGPT2."""
    os.makedirs(folder, exist_ok=True)
    rng = random.Random(1)
    if name == "gpt2":
        order = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        text = [chr(b) for b in order]
        text += [chr(256 + i) for i in range(256 - len(order))]
        vocab = {t: i for i, t in enumerate(text)}
        vocab["th"] = len(vocab)
        vocab["<|endoftext|>"] = len(vocab)
        with open(os.path.join(folder, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(vocab, f)
        with open(os.path.join(folder, "merges.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("#version: 0.2\nt h\n")
    else:
        chars = set()
        for s in SETS:
            with open(os.path.join(ROOT, "eval", s), encoding="utf-8") as f:
                chars |= set(f.read())
        for part in ("tool_tasks.py", "skill_tasks.py"):
            with open(os.path.join(ROOT, "tools", part), encoding="utf-8") as f:
                chars |= set(f.read())
        chars -= {" ", "\n", "\t", "\r", "\u2581"}
        vocab = {t: i for i, t in enumerate(["<s>", "</s>", "<usr>", "<pad>", "<sys>", "<unk>", "\u2581", "\n"] + sorted(chars))}
        merges = ["= 1", "< <", "> >"]  # "=1" is a token of KoGPT2 that once broke the calculator (chapter 6.41)
        for m in merges:
            vocab[m.replace(" ", "")] = len(vocab)
        special = [{"id": vocab[t], "content": t, "special": True} for t in ("<s>", "</s>", "<usr>", "<pad>", "<sys>", "<unk>")]
        with open(os.path.join(folder, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump({"added_tokens": special, "normalizer": SP_NORMALIZER, "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "add_prefix_space": True},
                       "model": {"type": "BPE", "unk_token": "<unk>", "vocab": vocab, "merges": merges}}, f, ensure_ascii=False)
    v, c, positions = len(vocab), 64, 1024
    shapes = {"wte.weight": [v, c], "wpe.weight": [positions, c], "ln_f.weight": [c], "ln_f.bias": [c]}
    shapes.update({"h.0." + k: s for k, s in {
        "ln_1.weight": [c], "ln_1.bias": [c], "attn.c_attn.weight": [c, 3 * c], "attn.c_attn.bias": [3 * c], "attn.c_proj.weight": [c, c], "attn.c_proj.bias": [c],
        "ln_2.weight": [c], "ln_2.bias": [c], "mlp.c_fc.weight": [c, 4 * c], "mlp.c_fc.bias": [4 * c], "mlp.c_proj.weight": [4 * c, c], "mlp.c_proj.bias": [c]}.items()})
    header, data, at = {}, [], 0
    for key, shape in shapes.items():
        n = shape[0] * (shape[1] if len(shape) > 1 else 1)
        norm = ".ln_" in key or key.startswith("ln_f")
        values = [1.0 if norm and key.endswith("weight") else 0.0 if len(shape) == 1 else rng.gauss(0, 0.02) for _ in range(n)]
        data.append(struct.pack("<{}f".format(n), *values))
        header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [at, at + 4 * n]}
        at += 4 * n
    text = json.dumps(header).encode()
    with open(os.path.join(folder, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + b"".join(data))


SP_NORMALIZER = {"type": "NFKC"}


# ---- measurement -------------------------------------------------------------
LINE = re.compile(r"^(rules|model)\s+right tool (\d+) of (\d+) .*needless call (\d+) of (\d+)")


def measure(tool_eval, ckpt, out):
    """{language: {"rules"|"model": [right, need, needless, none]}} over both sets"""
    rows = {"ko": [], "en": []}
    for s in SETS:
        with open(os.path.join(ROOT, "eval", s), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows["ko" if re.search("[가-힣]", json.loads(line)["request"]) else "en"].append(line.strip())
    score = {}
    for lang, lines in rows.items():
        path = os.path.join(out, "requests_{}.jsonl".format(lang))
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        score[lang] = {}
        for line in run([tool_eval, "--set", path, "--ckpt", ckpt, "--show"], os.path.join(out, "eval_{}.txt".format(lang)), LINE.pattern):
            m = LINE.match(line)
            if m:
                score[lang][m.group(1)] = [int(x) for x in m.groups()[1:]]
        if set(score[lang]) != {"rules", "model"}:
            raise Stop("no result in the output of tool_eval")
    score["both"] = {who: [a + b for a, b in zip(score["ko"][who], score["en"][who])] for who in ("rules", "model")}
    return score


def percent(a, b):
    return "{} of {} ({:.1f} %)".format(a, b, 100.0 * a / max(b, 1))


def verdict(score):
    (r, need, n, none), (rr, _, rn, _) = score["both"]["model"], score["both"]["rules"]
    if r >= GOAL_RIGHT * need and n <= GOAL_NEEDLESS * none:
        return "The goal is reached: this model can choose the tools itself (`--choose model`)."
    if r >= rr and n <= rn and (r, -n) != (rr, -rn):
        return "Better than the rules, but below the goal."
    return "Not better than the rules on both counts: the rules stay the default."


def report(path, results):
    names = {"ko": "Korean", "en": "English", "both": "**both**"}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Who chooses the tool: the trained models against the rules\n\n")
        f.write("180 hand-written requests (eval/), 90 that need a tool and 90 that need none. Goal: right tool in at least 95 %, a call without need in at most 2 %.\n\n")
        f.write("| | Requests | Right tool | Called without need |\n|---|---|---|---|\n")
        first = True
        for r in results:
            for who in (["rules"] if first else []) + ["model"]:
                for lang in ("ko", "en", "both"):
                    a = r["score"][lang][who]
                    f.write("| {} | {} | {} | {} |\n".format("Rules" if who == "rules" else r["title"], names[lang], percent(a[0], a[1]), percent(a[2], a[3])))
            first = False
        for r in results:
            f.write("\n## {}\n\n{}\n\n".format(r["title"], verdict(r["score"])))
            f.write("- Checkpoint: `{}`\n- Training: {}\n- Best validation loss {} at step {}\n- {}\n- Every wrong answer: `eval_ko.txt`, `eval_en.txt` in `{}`\n".format(
                r["ckpt"], r["settings"], r["val"], r["step"], r["speed"], r["out"]))


# ---- one model ---------------------------------------------------------------
def file_key(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def one(name, a, build, data):
    m = MODELS[name]
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    title = m["title"] + (" (tiny stand-in)" if a.smoke else "")
    say("\n== {}".format(title))

    start = a.init_from
    if start is None:
        start = os.path.join(out, "start.ckpt")
        if not os.path.isfile(start):
            folder = os.path.join(out, "weights") if a.smoke else os.path.join(ROOT, "external", name)
            say("1. weights: " + folder)
            tiny(name, folder) if a.smoke else weights(name, folder, a.download)
            run([program(build, "gpt2_import"), "--dir", folder, "--out", start + ".part"], os.path.join(out, "import.txt"))
            os.replace(start + ".part", start)
    say("1. start: " + start)

    steps, batch, block = a.steps, a.batch or m["batch"], a.block or m["block"]
    best, state, log = (os.path.join(out, f) for f in ("tools.ckpt", "state.bin", "log.csv"))
    command = [program(build, "gpt_train"), "--init-from", start, "--chat", data + "_train.jsonl", "--chat-val", data + "_val.jsonl", "--skip-results",
               "--block", str(block), "--batch", str(batch), "--steps", str(steps), "--lr", a.lr, "--warmup", str(min(100, steps // 10)),
               "--eval-every", str(max(1, min(250, steps // 4))), "--eval-batches", "16", "--eval-answers", "1", "--seed", "1",
               "--save", best, "--state", state, "--log", log]
    # What the run depends on. A finished or half-finished run with other settings is not mixed with this one.
    settings = {"start": file_key(start), "data": file_key(data + "_train.jsonl"), "val": file_key(data + "_val.jsonl"), "steps": steps, "batch": batch, "block": block, "lr": a.lr}
    marker, done = os.path.join(out, "settings.json"), os.path.join(out, "done")
    old = None
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8") as f:
            old = json.load(f)
    if old != settings or a.again:
        if old is not None and not a.again:
            raise Stop("{} holds a run with other settings:\n  there: {}\n  now:   {}\nAdd --again to replace it, or choose another folder with --out.".format(out, old, settings))
        for p in (done, state, best):
            if os.path.exists(p):
                os.remove(p)
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(settings, f)
    text = os.path.join(out, "train.txt")
    if os.path.isfile(done):
        say("2. training: done before")
    else:
        resume = os.path.isfile(state)
        say("2. training, {} steps{}".format(steps, ", going on where it stopped" if resume else ""))
        lines = run(command + (["--resume"] if resume else []), text, r"^(step|resumed|GPU memory|average)", append=resume)
        cut = next((re.search(r"chat: conversations train (\d+) .*cut to \d+ tokens: (\d+) train", x) for x in lines if x.startswith("chat: conversations")), None)
        if cut and int(cut.group(2)) > 0.01 * int(cut.group(1)):
            say("  note: {} of {} conversations did not fit into --block {} and were cut".format(cut.group(2), cut.group(1), block))
        open(done, "w").close()
        if os.path.exists(state):
            os.remove(state)  # three times the size of the model, and no longer needed

    say("3. measurement on the hand-written requests")
    score = measure(program(build, "tool_eval"), best, out)
    with open(log, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    low = min(rows, key=lambda r: float(r["val_loss"]))
    with open(text, encoding="utf-8") as f:
        speed = [x.strip() for x in f if x.startswith("average training throughput")][-1]
    say("  " + verdict(score).replace("`", ""))
    return {"title": title, "score": score, "ckpt": best, "out": out, "val": low["val_loss"], "step": low["step"], "speed": speed[0].upper() + speed[1:],
            "settings": "{} steps of {} conversations, window {}, learning rate {}, {} conversations in the file".format(steps, batch, block, a.lr, a.train)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="gpt2, kogpt2")
    ap.add_argument("--smoke", action="store_true", help="the whole way with tiny made-up models")
    ap.add_argument("--download", action="store_true", help="fetch missing weights from Hugging Face into external/")
    ap.add_argument("--build", help="folder with the programs [build-cuda, else build]")
    ap.add_argument("--out", help="folder for everything that is written [out/train_tools]")
    ap.add_argument("--init-from", help="start from this chat or GPT checkpoint instead of the imported weights (one model only)")
    ap.add_argument("--steps", type=int, help="[4000]")
    ap.add_argument("--train", type=int, help="conversations to make up [60000]")
    ap.add_argument("--batch", type=int, help="conversations per step [gpt2 8, kogpt2 16]")
    ap.add_argument("--block", type=int, help="tokens per conversation [gpt2 256, kogpt2 128]")
    ap.add_argument("--lr", default="1e-4", help="[1e-4]")
    ap.add_argument("--again", action="store_true", help="train anew, replacing the run in --out")
    ap.add_argument("--allow-cpu", action="store_true", help="train without a GPU (days for the real models)")
    a = ap.parse_args()
    a.models = list(dict.fromkeys(a.models)) or (list(MODELS) if a.smoke else [])
    if not a.models or any(m not in MODELS for m in a.models):
        ap.error("name the models: gpt2, kogpt2, or both (or --smoke)")
    if a.init_from:
        a.init_from = os.path.abspath(a.init_from)
        if len(a.models) != 1 or a.smoke:
            ap.error("--init-from goes with one model")
        if not os.path.isfile(a.init_from):
            ap.error("there is no " + a.init_from)
    a.steps = a.steps or (40 if a.smoke else 4000)
    a.train = a.train or (400 if a.smoke else 60000)
    a.out = os.path.abspath(a.out or os.path.join(ROOT, "out", "train_tools_smoke" if a.smoke else "train_tools"))
    try:
        build = find_build(a.build)
        for p in ("gpt2_import", "gpt_train", "tool_eval"):
            program(build, p)
        if not a.smoke and not a.allow_cpu and not has_cuda(build):
            raise Stop("{} was built without CUDA, or there is no NVIDIA GPU: training would take days.\nBuild with -DNN_USE_CUDA=ON (docs/05_usage.md, 5.2), or add --allow-cpu.".format(build))
        os.makedirs(a.out, exist_ok=True)
        if not a.smoke and shutil.disk_usage(a.out).free < 4e9 * len(a.models):
            raise Stop("less than {} GB free in {}".format(4 * len(a.models), a.out))
        data = os.path.join(a.out, "data_{}".format(a.train))
        say("programs: {}\noutput:   {}".format(build, a.out))
        if not os.path.isfile(data + ".done"):
            run([sys.executable, os.path.join(ROOT, "tools", "tool_tasks.py"), data, "--train", str(a.train), "--val", "100" if a.smoke else "600"], data + ".txt")
            open(data + ".done", "w").close()
        results = []
        for name in a.models:
            results.append(one(name, a, build, data))
            report(os.path.join(a.out, "report.md"), results)
        say("\nreport: " + os.path.join(a.out, "report.md"))
        if a.smoke:
            say("The whole way works. The numbers mean nothing: these models are made up.")
        return 0
    except Stop as e:
        print("error: {}".format(e), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped; the same command goes on from the last evaluation", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
