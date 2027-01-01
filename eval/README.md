# Fixed request sets (M6 phase 5)

The same 100 requests in English (`requests_en.jsonl`) and Korean (`requests_ko.jsonl`), each with a reference answer and automatic checks. They were written for this repository and are licensed with it. Every chat model is scored on the same set after every training step, so the numbers can be compared (chapter 6.38).

| Category | Requests | Checked by |
|---|---|---|
| fact | 30 | the expected name or number; wrong alternatives excluded |
| arithmetic | 10 | the result |
| format | 20 | keywords and a word limit (two requests have only the limit and stay open) |
| rewrite | 15 | the expected word or phrase |
| classify | 10 | the expected label; the opposite excluded |
| open | 15 | nothing: chrF against the reference, then a person or a stronger model |

```bash
lm_chat --ckpt CKPT --eval-set eval/requests_en.jsonl --max-tokens 128 --report-out r.json --answers-out a.jsonl
lm_chat --eval-set eval/requests_en.jsonl --check-set
```

The format is in chapter 5 ("Request sets"). When adding or changing a request:

- Keep the `id` of every existing request; add new ones at the end of their category. Change both languages together, so the two sets stay parallel.
- Write checks that a correct answer in other words still passes: list synonyms and plural forms as alternatives (`["banana", "bananas"]`), since an ASCII alternative only matches whole words.
- In Korean, avoid one-syllable alternatives that occur inside common words (such as `게` or `구`).
- If the request itself contains an alternative (yes/no and multiple-choice questions), an answer can pass by repeating the question. Add the wrong options or wrong statements as `exclude` ("table is an animal"). `--check-set` lists such include groups as notes.
- Run `--check-set` on both files: every reference must pass its own checks. ctest does the same (`request_set_en`, `request_set_ko`).
- A changed file has a new fingerprint (`request_set_fnv1a` in the report): numbers from different fingerprints are not comparable.

A person or a stronger model can judge the open answers and any verdict from the `--answers-out` file. Name the judge next to the numbers.

## Requests that need a tool, or none

`tool_requests.jsonl` (120) and `tool_requests_2.jsonl` (60) are for `tool_eval` ([chapter 11.7](../docs/11_tools.md)). Each line has the `request`; `seen`, what the detector would answer for picture 1, 2, ...; `tools`, the right calls (empty: none is needed); and `want`, of which one must stand in the answer. Do not change them after looking at a model's errors: write a new file instead.
