"""EvolvTrip / LitCharToM: the out-of-distribution test set, with its controls.

The benchmark asks four-option questions about a literary character's beliefs,
emotions, intentions and desires, from a plot summary and a scenario (Yang et
al., 2025). The released test file holds the paper's own prompts, so the
protocol is fixed: the prompt is sent as released and the answer is the letter
in the ``{"answer": "X"}`` object the prompt asks for.

Two properties of the released set decide how any score on it should be read,
and this module measures both before a model is run:

- **The answer key is lopsided.** One letter is correct far more often than a
  quarter of the time, so answering that letter every time is a baseline, not
  chance.
- **The correct option is often the longest.** The distractors are short,
  absolute statements ("He believes they are outdated and irrelevant"); the
  answer is the hedged one. Picking the longest option is a second baseline.

A model's score is also reported under circular evaluation (MMBench): each
question is asked once per rotation of its options, and counts only if every
rotation is answered correctly, so a preference for a position cannot score.

    python -m dsg.bench.evolvtrip --baselines-only
    python -m dsg.bench.evolvtrip --model qwen3.5:4b --circular
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DATA = Path("data/bench/evolvtrip_hf/ood_test_book.json")
OUT = Path("audit/bench/evolvtrip.json")
LETTERS = ("A", "B", "C", "D")
_OPTION = re.compile(r"^\s*([ABCD])\.\s*(.*?)\s*$")
_ANSWER = re.compile(r"""\{\s*["']?answer["']?\s*:\s*["']?([ABCD])["']?\s*\}""", re.I)


@dataclass(frozen=True)
class Item:
    index: int
    prompt: str
    options: dict[str, str]
    answer: str
    book: str
    character: str
    kind: str


def options_of(prompt: str) -> dict[str, str]:
    block = prompt.split("CANDIDATE CHOICES:", 1)[1].split("First, identify", 1)[0]
    out = {}
    for line in block.strip().splitlines():
        m = _OPTION.match(line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def load(path: Path = DATA) -> list[Item]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    items = []
    for i, r in enumerate(rows):
        prompt = next(m["content"] for m in r["messages"] if m["role"] == "user")
        items.append(Item(i, prompt, options_of(prompt), r["correct_answer"], r["book_name"],
                          r["character"], r["qa_type"].replace(" Multiple Choice Question", "")))
    return items


def rotate(item: Item, k: int) -> tuple[str, str]:
    """The prompt with its options moved down ``k`` places, and the new answer letter."""
    texts = [item.options[c] for c in LETTERS]
    texts = texts[-k:] + texts[:-k] if k else texts
    block = "\n".join(f"{c}. {t}" for c, t in zip(LETTERS, texts, strict=True))
    head, rest = item.prompt.split("CANDIDATE CHOICES:", 1)
    tail = rest.split("First, identify", 1)[1]
    prompt = f"{head}CANDIDATE CHOICES:\n{block}\n\nFirst, identify{tail}"
    answer = LETTERS[(LETTERS.index(item.answer) + k) % 4]
    return prompt, answer


def parse_answer(text: str) -> str | None:
    found = _ANSWER.findall(text or "")
    return found[-1].upper() if found else None


def baselines(items: Sequence[Item]) -> dict:
    """Scores that need no model: what a score on this set must be compared with."""
    n = len(items)
    key = Counter(it.answer for it in items)
    majority, count = key.most_common(1)[0]

    def longest(it: Item) -> str:
        return max(LETTERS, key=lambda c: (len(it.options[c]), -LETTERS.index(c)))

    by_kind: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_kind[it.kind].append(it)
    return {
        "questions": n,
        "answer_key": {c: key.get(c, 0) for c in LETTERS},
        "chance": 25.0,
        "always_majority_letter": {"letter": majority, "accuracy": round(100 * count / n, 2)},
        "longest_option": round(100 * sum(longest(it) == it.answer for it in items) / n, 2),
        "longest_option_by_kind": {
            k: round(100 * sum(longest(it) == it.answer for it in group) / len(group), 2)
            for k, group in sorted(by_kind.items())},
    }


def run_model(items: Sequence[Item], llm, circular: bool, max_tokens: int = 600) -> dict:
    rows = []
    for it in items:
        rotations = range(4) if circular else range(1)
        answers, golds = [], []
        for k in rotations:
            prompt, gold = rotate(it, k)
            raw = llm.ask([{"role": "user", "content": prompt}], max_tokens=max_tokens)
            answers.append(parse_answer(raw))
            golds.append(gold)
        rows.append({"index": it.index, "kind": it.kind, "book": it.book,
                     "answers": answers, "golds": golds,
                     "correct_first": answers[0] == golds[0],
                     "correct_all": all(a == g for a, g in zip(answers, golds, strict=True))})
    n = len(rows)
    out = {"questions": n,
           "accuracy": round(100 * sum(r["correct_first"] for r in rows) / n, 2),
           "unparsed": sum(r["answers"][0] is None for r in rows),
           "predicted_letters": dict(Counter(r["answers"][0] for r in rows))}
    if circular:
        out["circular_accuracy"] = round(100 * sum(r["correct_all"] for r in rows) / n, 2)
    out["rows"] = rows
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--circular", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    items = load(args.data)
    payload: dict = {"benchmark": "EvolvTrip OOD test set (ood_test_book.json)",
                     "argv": list(sys.argv if argv is None else argv),
                     "baselines": baselines(items)}
    if not args.baselines_only:
        from dsg.bench.llm import BenchLLM

        subset = items[: args.limit] if args.limit else items
        payload["model"] = args.model
        payload["run"] = run_model(subset, BenchLLM(args.model), args.circular)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "run"}, indent=1))
    if "run" in payload:
        print({k: v for k, v in payload["run"].items() if k != "rows"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
