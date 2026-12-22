"""Quality and repetition of generated answers against their references.

Reads the JSON Lines file of `lm_chat --eval ... --answers-out FILE` (one
object per answer: request, reference, answer) and prints, for the answers
and for the references:

  chrF      character n-gram F-score against the reference (Popovic, 2015):
            n = 1..6, beta = 2, spaces removed, averaged over answers (0-100)
  repeated  share of texts in which some character 10-gram occurs twice
            (a repeated phrase; tokenizer-independent)
  distinct  distinct character 4-grams / all character 4-grams, pooled
  length    characters per text

    python tools/answer_quality.py base.jsonl rp12.jsonl ...

Several files give one row each, so settings can be compared side by side.
"""

import json
import sys
from collections import Counter


def ngrams(s, n):
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyp, ref, max_n=6, beta=2.0):
    hyp, ref = hyp.replace(" ", ""), ref.replace(" ", "")
    precs, recs = [], []
    for n in range(1, max_n + 1):
        h, r = ngrams(hyp, n), ngrams(ref, n)
        if not h or not r:
            continue
        match = sum((h & r).values())
        precs.append(match / sum(h.values()))
        recs.append(match / sum(r.values()))
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * p * r / (b2 * p + r)


def repeated(s, n=10):
    seen = set()
    for i in range(len(s) - n + 1):
        g = s[i:i + n]
        if g in seen:
            return True
        seen.add(g)
    return False


def stats(texts):
    grams = Counter()
    for t in texts:
        grams.update(ngrams(t, 4))
    total = sum(grams.values())
    return (100.0 * sum(repeated(t) for t in texts) / len(texts),
            len(grams) / total if total else 0.0,
            sum(len(t) for t in texts) / len(texts))


def main(paths):
    print(f"{'file':<28} {'n':>4} {'chrF':>6} {'repeated %':>10} {'distinct-4':>10} {'chars':>7}")
    refs_row = None
    for path in paths:
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        answers = [r["answer"] for r in rows]
        refs = [r["reference"] for r in rows]
        score = sum(chrf(a, r) for a, r in zip(answers, refs)) / len(rows)
        rep, dist, length = stats(answers)
        print(f"{path:<28} {len(rows):>4} {score:>6.2f} {rep:>10.1f} {dist:>10.3f} {length:>7.1f}")
        refs_row = refs_row or (len(rows), stats(refs))
    if refs_row:
        n, (rep, dist, length) = refs_row
        print(f"{'(references)':<28} {n:>4} {'':>6} {rep:>10.1f} {dist:>10.3f} {length:>7.1f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
