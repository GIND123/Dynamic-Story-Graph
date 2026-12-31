"""FlawedFictions: does a short story contain a continuity error, and where?

Ahuja et al. (COLM 2025) built the set by negating a fact from a story's first
act in a counterfactual rewrite of its later acts, so the error is a later
sentence that contradicts an earlier one. Half of the 414 stories have one. Two
scores are reported: accuracy of the yes/no decision, and CEEval-Full, which
also requires, for a story with an error, that the quoted lines include one
error sentence and one contradicted sentence. Both are reimplemented from the
authors' ``src/detect_cont_errors.py`` and ``src/localization_metrics.py``.

Two systems are run:

- ``official``: the authors' prompt, one model call, their output parser.
- ``dsg``: the question split the way DSG splits it. A continuity error is a
  later statement that cannot hold together with an earlier one, which is a
  claim about a *pair* of sentences. The model first proposes candidate pairs
  from the numbered sentences, then judges each pair on its own, with the
  story as context and with the explanations the story might give (time
  passing, a lie, a mistake, a change) named. The story is flagged when a pair
  is confirmed, and the confirmed pair is the localisation, so CEEval needs no
  further quoting.

    python -m dsg.bench.flawedfictions --system official --limit 40
    python -m dsg.bench.flawedfictions --system dsg --limit 40
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DATA = Path("data/bench/flawedfictions_hf/data/flawed_fictions-00000-of-00001.parquet")
PROMPTS = Path("data/bench/FlawedFictions/prompts")
OUT = Path("audit/bench/flawedfictions.json")


@dataclass(frozen=True)
class Story:
    id: str
    html: str
    error: bool
    error_lines: tuple[str, ...]
    contradicted_lines: tuple[str, ...]


def listify(lines: str) -> list[str]:
    """The authors' ``listify_lines``: <li> items or newline-separated lines."""
    parts = lines.split("</li>") if "<li>" in lines else lines.split("\n")
    parts = [p.strip().replace("-", "").replace("*", "").strip() for p in parts]
    return [p for p in parts if p != ""]


def load(path: Path = DATA) -> list[Story]:
    import pandas as pd

    out = []
    for _, r in pd.read_parquet(path).iterrows():
        error = bool(r["cont_error"])
        out.append(Story(
            str(r["example_id"]), str(r["story"]), error,
            tuple(listify(str(r["cont_error_lines"]))) if error else (),
            tuple(listify(str(r["contradicted_lines"]))) if error else ()))
    return out


# ----------------------------------------------------------- the authors' metric
def _strip_markup(text: str) -> str:
    text = re.sub(r"\[.*?\]", "", text)
    for tag in ("<li>", "</li>", "<br>", "<br/>", "<p>", "</p>", "<m>", "</m>"):
        text = text.replace(tag, " ")
    return text


def preprocess_sent(sent: str) -> str:
    """The authors' ``preprocess_sent``. (Their curly-quote replacement lost its
    characters in the released source and does nothing; the punctuation strip
    below removes those marks anyway.)"""
    sent = sent.lower().replace("•", "")
    sent = re.sub(r"\[.*?\]", "", sent)
    for tag in ("<li>", "</li>", "<br>", "<br/>", "<p>", "</p>", "<m>", "</m>"):
        sent = sent.replace(tag, " ")
    sent = re.sub(r"[^\w\s]", "", sent)
    return re.sub(r"\s+", " ", sent).strip()


def sentences(text: str) -> list[str]:
    """NLTK's ``sent_tokenize``, which the authors' metric is defined with."""
    try:
        from nltk import sent_tokenize
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise SystemExit("the FlawedFictions metric needs nltk (pip install nltk)") from err
    return sent_tokenize(text)


def story_sentences(story_html: str) -> list[str]:
    return sentences(_strip_markup(story_html))


def full_lines(story_html: str, quoted: Sequence[str]) -> set[int]:
    """Indices of the story sentences a quoted line falls inside (``extract_full_line``)."""
    lines = story_sentences(story_html)
    hits: set[int] = set()
    for q in quoted:
        for piece in sentences(re.sub(r"\[.*?\]", "", q)):
            p = preprocess_sent(piece)
            for i, line in enumerate(lines):
                if p in preprocess_sent(line):
                    hits.add(i)
    return hits


def ceeval_full(story: Story, flagged: bool, error_lines: Sequence[str],
                contradicted_lines: Sequence[str]) -> float:
    """The authors' non-strict ``eval_cont_error_localization_on_example``."""
    if flagged != story.error:
        return 0.0
    if not flagged:
        return 1.0
    err = full_lines(story.html, error_lines) & full_lines(story.html, story.error_lines)
    con = (full_lines(story.html, contradicted_lines)
           & full_lines(story.html, story.contradicted_lines))
    return float(bool(err) and bool(con))


def parse_official(response: str) -> dict:
    """The authors' ``parse_output``: the decision, the error lines, the contradicted lines."""

    def clean(lines: str) -> list[str]:
        parts = [p.strip().replace("-", "").replace("*", "").strip() for p in lines.split("\n")]
        return [p for p in parts if p != ""]

    def between(tag: str, missing: str) -> str:
        if f"<{tag}>" not in response:
            return missing
        rest = response.split(f"<{tag}>")[1]
        return (rest.split(f"</{tag}>")[0] if f"</{tag}>" in rest else rest).strip()

    if "<response>" not in response:
        return {"flagged": False, "error_lines": [], "contradicted_lines": []}
    if "<decision>" not in response:
        flagged = False
    else:
        flagged = "no continuity error found" not in between("decision", "").lower()
    return {"flagged": flagged,
            "error_lines": clean(between("error_lines", "No error lines found")),
            "contradicted_lines": clean(between("contradicted_lines",
                                                "No contradicted lines found"))}


def official_prompt(story: Story, template: str = "conterror_detector_prompt_cot") -> str:
    text = (PROMPTS / f"{template}.txt").read_text(encoding="utf-8")
    return text.format(story=story.html)


# ------------------------------------------------------------------- DSG pipeline
PROPOSE_PROMPT = "\n".join([
    "Below is a short story, split into numbered sentences.",
    "",
    "{numbered}",
    "",
    "A continuity error is a later sentence that cannot be true together with something "
    "established earlier in the story, where nothing in the story explains the difference.",
    "List up to {k} pairs of sentences that are the most likely to be a continuity error: "
    "the later sentence and the earlier sentence it would contradict. If no pair is at all "
    "suspicious, give an empty list.",
    'Reply in JSON: {{"pairs": [{{"later": <number>, "earlier": <number>}}]}}',
])

VERIFY_PROMPT = "\n".join([
    "Below is a short story, split into numbered sentences.",
    "",
    "{numbered}",
    "",
    "Earlier, sentence {e}: {earlier}",
    "Later, sentence {l}: {later}",
    "",
    "Can both sentences be true in this story? Things that can make them compatible: time "
    "passing or the situation changing between them, a character lying, being mistaken or "
    "speaking figuratively, the two sentences being about different things, or the story "
    "itself explaining the difference. Answer \"contradiction\" only if, read in the whole "
    "story, the later sentence plainly cannot be true given the earlier one.",
    'Reply in JSON: {{"verdict": "compatible"}} or {{"verdict": "contradiction"}}',
])

PROPOSE_SCHEMA = {"type": "object", "properties": {"pairs": {"type": "array", "maxItems": 5,
                  "items": {"type": "object", "properties": {"later": {"type": "integer"},
                                                             "earlier": {"type": "integer"}},
                            "required": ["later", "earlier"]}}}, "required": ["pairs"]}
VERIFY_SCHEMA = {"type": "object", "properties": {"verdict": {
    "type": "string", "enum": ["compatible", "contradiction"]}}, "required": ["verdict"]}


def numbered(lines: Sequence[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(lines, 1))


def run_dsg(story: Story, llm, k: int = 3, votes: int = 3) -> dict:
    lines = story_sentences(story.html)
    body = numbered(lines)
    raw = llm.ask([{"role": "user", "content": PROPOSE_PROMPT.format(numbered=body, k=k)}],
                  max_tokens=160, schema=PROPOSE_SCHEMA)
    try:
        pairs = json.loads(raw).get("pairs", [])
    except (json.JSONDecodeError, AttributeError):
        pairs = []
    seen, checked = set(), []
    for pair in pairs[:k]:
        try:
            later, earlier = int(pair["later"]), int(pair["earlier"])
        except (KeyError, TypeError, ValueError):
            continue
        if earlier > later:
            earlier, later = later, earlier
        if not (1 <= earlier < later <= len(lines)) or (earlier, later) in seen:
            continue
        seen.add((earlier, later))
        prompt = VERIFY_PROMPT.format(numbered=body, e=earlier, earlier=lines[earlier - 1],
                                      l=later, later=lines[later - 1])
        verdicts = []
        for v in range(votes):
            out = llm.ask([{"role": "user", "content": prompt}], max_tokens=20,
                          temperature=0.0 if v == 0 else 0.7, seed=v, schema=VERIFY_SCHEMA)
            try:
                verdicts.append(json.loads(out)["verdict"])
            except (json.JSONDecodeError, KeyError, TypeError):
                verdicts.append("compatible")
        share = verdicts.count("contradiction") / len(verdicts)
        checked.append({"earlier": earlier, "later": later, "contradiction_share": share})
    best = max(checked, key=lambda c: c["contradiction_share"], default=None)
    flagged = best is not None and best["contradiction_share"] > 0.5
    return {"flagged": flagged,
            "error_lines": [lines[best["later"] - 1]] if flagged else [],
            "contradicted_lines": [lines[best["earlier"] - 1]] if flagged else [],
            "score": best["contradiction_share"] if best else 0.0,
            "pairs": checked}


def run(stories: Sequence[Story], llm, system: str, max_tokens: int = 1500) -> dict:
    rows = []
    for s in stories:
        if system == "official":
            raw = llm.ask([{"role": "user", "content": official_prompt(s)}],
                          max_tokens=max_tokens)
            got = parse_official(raw)
        else:
            got = run_dsg(s, llm)
        full = ceeval_full(s, got["flagged"], got["error_lines"], got["contradicted_lines"])
        rows.append({"id": s.id, "error": s.error, **got, "ceeval_full": full})
    n = len(rows)
    tp = sum(r["flagged"] and r["error"] for r in rows)
    fp = sum(r["flagged"] and not r["error"] for r in rows)
    pos = sum(r["error"] for r in rows)
    return {"stories": n,
            "accuracy": round(sum(r["flagged"] == r["error"] for r in rows) / n, 4),
            "ceeval_full": round(sum(r["ceeval_full"] for r in rows) / n, 4),
            "flagged_share": round(sum(r["flagged"] for r in rows) / n, 4),
            "recall": round(tp / pos, 4) if pos else None,
            "false_positive_rate": round(fp / (n - pos), 4) if n - pos else None,
            "rows": rows}


def balanced_subset(stories: Sequence[Story], limit: int | None) -> list[Story]:
    """The first ``limit`` stories, half with errors and half without, in file order."""
    if not limit:
        return list(stories)
    pos = [s for s in stories if s.error][: limit // 2]
    neg = [s for s in stories if not s.error][: limit - len(pos)]
    return sorted(pos + neg, key=lambda s: stories.index(s))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--system", choices=("official", "dsg"), default="dsg")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=1500,
                    help="reply limit for the authors' prompt; a reply cut off before its "
                         "decision is scored as 'no error found'")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    from dsg.bench.llm import BenchLLM

    stories = balanced_subset(load(args.data), args.limit)
    result = run(stories, BenchLLM(args.model, num_ctx=8192), args.system,
                 args.max_tokens)
    payload = {"benchmark": "FlawedFictions (kahuja/flawed-fictions, main split)",
               "model": args.model, "system": args.system,
               "max_tokens": args.max_tokens,
               "argv": list(sys.argv if argv is None else argv), **result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in payload.items() if k != "rows"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
