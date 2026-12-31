"""FlawedFictions with a graded judge: propose widely, score each pair, set the bar on dev.

``flawedfictions --system dsg`` asks a yes/no question about each candidate pair.
On its 40-story pilot a large model proposed the true pair for 12 of 20 errors
and then rejected 9 of the 12, so the loss is in the verdict. Here:

- proposals are the union of the pairs from several samples of the proposal
  prompt and of the authors' own prompt (its quoted lines, mapped to sentences);
- each pair gets a 0-100 rating of how likely it is to be an unintended error,
  averaged over ``votes`` samples, and the story's score is its best pair's;
- the story is flagged when the score reaches a threshold.

``vote`` is the matching control without the split into pairs: the authors'
prompt sampled the same number of times, scored by the share of "error" replies.

The threshold is chosen on the first 100 stories (``balanced_subset``) for
accuracy, and the headline is the other 314, which play no part in the choice.

    python -m dsg.bench.flawedfictions_graded --model gpt-oss-120b:medium --system graded
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from dsg.bench import flawedfictions as ff

DEV = 100
SAMPLES = 5  # of the authors' prompt
PROPOSALS = 3  # of the pair-proposal prompt
MOST_PAIRS = 6
MAX_TOKENS = 4096

JUDGE_PROMPT = "\n".join([
    "Below is a short story, split into numbered sentences. It may have been edited so that a "
    "later part no longer agrees with something established earlier; many stories were not "
    "edited.",
    "",
    "{numbered}",
    "",
    "Earlier, sentence {e}: {earlier}",
    "Later, sentence {l}: {later}",
    "",
    "How likely is it that these two sentences are an unintended continuity error, that is, that "
    "the later one conflicts with a fact the earlier one establishes? Weigh the ordinary "
    "explanations: time passing, a change the story shows, a lie or mistake by a character, "
    "figurative speech, or the sentences being about different things. Magic or odd events that "
    "belong to the story's world are not errors.",
    'Reply in JSON with a number from 0 (certainly no error) to 100 (certainly an error): '
    '{{"likelihood": <number>}}',
])
JUDGE_SCHEMA = {"type": "object", "properties": {"likelihood": {
    "type": "integer", "minimum": 0, "maximum": 100}}, "required": ["likelihood"]}


def _sample(llm, prompt: str, i: int, **kw) -> str:
    return llm.ask([{"role": "user", "content": prompt}], temperature=0.0 if i == 0 else 0.8,
                   seed=i, **kw)


def _match(quoted: Sequence[str], lines: Sequence[str]) -> list[int]:
    """Sentence numbers (1-based) that the quoted lines correspond to."""
    norm = [ff.preprocess_sent(s) for s in lines]
    out = []
    for q in quoted:
        p = ff.preprocess_sent(q)
        if len(p) < 8:
            continue
        out += [i for i, s in enumerate(norm, 1) if s and (p in s or (len(s) > 20 and s in p))]
    return out


def official_samples(story: ff.Story, llm) -> list[dict]:
    prompt = ff.official_prompt(story)
    return [ff.parse_official(_sample(llm, prompt, i, max_tokens=MAX_TOKENS))
            for i in range(SAMPLES)]


def vote(story: ff.Story, llm) -> dict:
    got = official_samples(story, llm)
    yes = [g for g in got if g["flagged"]]
    # The localisation quoted most often among the replies that found an error.
    best = Counter((tuple(g["error_lines"]), tuple(g["contradicted_lines"])) for g in yes)
    err, con = best.most_common(1)[0][0] if best else ((), ())
    return {"score": len(yes) / len(got), "error_lines": list(err),
            "contradicted_lines": list(con)}


def candidate_pairs(story: ff.Story, lines: Sequence[str], llm) -> list[tuple[int, int]]:
    count: Counter = Counter()
    prompt = ff.PROPOSE_PROMPT.format(numbered=ff.numbered(lines), k=5)
    for i in range(PROPOSALS):
        try:
            raw = json.loads(_sample(llm, prompt, i, max_tokens=200, schema=ff.PROPOSE_SCHEMA))
            pairs = {tuple(sorted((int(p["earlier"]), int(p["later"])))) for p in raw["pairs"]}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pairs = set()
        count.update(p for p in pairs if 1 <= p[0] < p[1] <= len(lines))
    for g in official_samples(story, llm):
        if g["flagged"]:
            count.update({(e, lt) for e in _match(g["contradicted_lines"], lines)[:3]
                          for lt in _match(g["error_lines"], lines)[:3] if e < lt})
    return [p for p, _ in sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[:MOST_PAIRS]]


def graded(story: ff.Story, llm, votes: int = 2) -> dict:
    lines = ff.story_sentences(story.html)
    body, checked = ff.numbered(lines), []
    for e, lt in candidate_pairs(story, lines, llm):
        prompt = JUDGE_PROMPT.format(numbered=body, e=e, earlier=lines[e - 1], l=lt,
                                     later=lines[lt - 1])
        marks = []
        for i in range(votes):
            try:
                marks.append(int(json.loads(_sample(llm, prompt, i, max_tokens=30,
                                                    schema=JUDGE_SCHEMA))["likelihood"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                marks.append(0)
        checked.append({"earlier": e, "later": lt, "likelihood": sum(marks) / len(marks) / 100})
    best = max(checked, key=lambda c: c["likelihood"], default=None)
    return {"score": best["likelihood"] if best else 0.0,
            "error_lines": [lines[best["later"] - 1]] if best else [],
            "contradicted_lines": [lines[best["earlier"] - 1]] if best else [],
            "pairs": checked}


SYSTEMS = {"graded": graded, "vote": vote}


def summary(rows: Sequence[dict], bar: float) -> dict:
    n, pos = len(rows), sum(r["error"] for r in rows)
    flag = [r["score"] >= bar for r in rows]
    tp = sum(f and r["error"] for f, r in zip(flag, rows, strict=True))
    fp = sum(flag) - tp
    return {"stories": n, "accuracy": round((tp + n - pos - fp) / n, 4),
            "ceeval_full": round(sum(r["ceeval_if_flagged"] if f else float(not r["error"])
                                     for f, r in zip(flag, rows, strict=True)) / n, 4),
            "recall": round(tp / pos, 4) if pos else None,
            "false_positive_rate": round(fp / (n - pos), 4) if n > pos else None}


def choose_bar(rows: Sequence[dict]) -> float:
    """The threshold with the best dev accuracy; the middle one when several tie."""
    bars = sorted({r["score"] for r in rows if r["score"] > 0}) + [1.01]
    acc = [summary(rows, b)["accuracy"] for b in bars]
    ties = [b for b, a in zip(bars, acc, strict=True) if a == max(acc)]
    return ties[len(ties) // 2]


def run(stories: Sequence[ff.Story], llm, system: str) -> list[dict]:
    rows = []
    for s in stories:
        got = SYSTEMS[system](s, llm)
        rows.append({"id": s.id, "error": s.error, **got, "ceeval_if_flagged": ff.ceeval_full(
            s, True, got["error_lines"], got["contradicted_lines"])})
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", choices=tuple(SYSTEMS), default="graded")
    ap.add_argument("--dev-only", action="store_true", help="read the 100 tuning stories only")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from dsg.bench.llm import BenchLLM

    stories = ff.load()
    dev = ff.balanced_subset(stories, DEV)
    ids = {s.id for s in dev}
    llm = BenchLLM(args.model, num_ctx=8192, host=args.host)
    dev_rows = run(dev, llm, args.system)
    bar = choose_bar(dev_rows)
    payload = {"benchmark": "FlawedFictions (kahuja/flawed-fictions, main split)",
               "model": args.model, "system": args.system, "threshold": bar,
               "argv": list(sys.argv if argv is None else argv),
               "dev": summary(dev_rows, bar)}
    rows = dev_rows
    if not args.dev_only:
        held = run([s for s in stories if s.id not in ids], llm, args.system)
        rows = dev_rows + held
        payload |= {"held_out": summary(held, bar), "all": summary(rows, bar)}
    print(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**payload, "rows": rows}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
