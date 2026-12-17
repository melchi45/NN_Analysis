"""Convert databricks-dolly-15k (or a translation with the same fields) to the
chat JSON Lines that gpt_train --chat and lm_chat --eval read.

    python tools/dolly_to_chat.py databricks-dolly-15k.jsonl runs/dolly/dolly \
        --max-chars 900 --val 500 --test 500

Each record becomes one conversation: the user message is the instruction,
followed by a blank line and the context when there is one; the assistant
message is the response. "task" is the Dolly category. Records whose user and
assistant text together exceed --max-chars are dropped, so that most rows fit
the training window. The split is a seeded shuffle of the record numbers, and
the record number is kept in "id", so that a translation of the same records
can be split the same way with --ids-from.

The data is not part of this repository (CC BY-SA 3.0); see chapter 6.23.
"""
import argparse
import json
import random


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_conversation(i, r):
    user = r["instruction"].strip()
    ctx = (r.get("context") or "").strip()
    if ctx:
        user += "\n\n" + ctx
    return {"id": i, "task": r.get("category", ""),
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": r["response"].strip()}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("out_prefix", help="writes PREFIX_train.jsonl, PREFIX_val.jsonl, PREFIX_test.jsonl")
    ap.add_argument("--max-chars", type=int, default=900)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ids-from", help="prefix of an earlier split: reuse its record numbers per split")
    a = ap.parse_args()

    recs = read_jsonl(a.input)
    convs = {}
    for i, r in enumerate(recs):
        c = to_conversation(i, r)
        if not c["messages"][0]["content"] or not c["messages"][1]["content"]:
            continue
        if sum(len(m["content"]) for m in c["messages"]) <= a.max_chars:
            convs[i] = c

    if a.ids_from:
        splits = {}
        for name in ("train", "val", "test"):
            ids = [r["id"] for r in read_jsonl(f"{a.ids_from}_{name}.jsonl")]
            splits[name] = [convs[i] for i in ids if i in convs]
    else:
        ids = sorted(convs)
        random.Random(a.seed).shuffle(ids)
        test, val, train = ids[:a.test], ids[a.test:a.test + a.val], ids[a.test + a.val:]
        splits = {"train": [convs[i] for i in train], "val": [convs[i] for i in val],
                  "test": [convs[i] for i in test]}

    for name, rows in splits.items():
        with open(f"{a.out_prefix}_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in rows:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(recs)} records, {len(convs)} within {a.max_chars} characters: "
          + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))


if __name__ == "__main__":
    main()
