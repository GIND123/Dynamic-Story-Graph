"""Graph proposes, model decides: a language model settles the quotes the dialogue graph doubts.

The dialogue graph (``dsg.bench.pdnc_dialogue``) first reads a novel alone. Every
quote whose belief falls below ``tau`` is then put to a model. It sees the
passage around the quote, with the speakers of the quotes the graph is sure of
written into their marks, and chooses the speaker among the graph's ``k`` best
candidates or "someone else". The candidates are listed in alphabetical order,
so a model's liking for the first option cannot echo the graph's ranking. The
model answers with one letter; the letter probabilities are read from that
token's log-probabilities. They return to the graph as evidence: a candidate's
emission is multiplied by (q + floor) ** gamma, where q is its letter's
probability, and every other character's by the same function of the
probability of "someone else". ``gamma`` and ``floor`` are chosen on the six
second-release novels and fixed before the 22 published novels are scored.

Which quotes are asked depends only on the graph's belief, never on the gold
speakers. Reading is non-causal ("full"): the passage reaches past the quote
and the written-in speakers come from the smoothed graph, as in the published
whole-text protocols. The cast defaults to the speaking characters, the
candidate set of the published protocol (``pdnc_dialogue.speaking_cast``);
``--cast full`` offers PDNC's whole character list. The answers file records
the cast, and scoring reads with the cast the questions were asked with.

    python -m dsg.bench.pdnc_ask ask --split dev --model qwen3.5:4b
    python -m dsg.bench.pdnc_ask ask --split test --model qwen3.5:4b
    python -m dsg.bench.pdnc_ask score --votes e1-qwen7b-v3-raw.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsg.bench import pdnc_dialogue as pd

ANSWERS = Path("audit/bench/pdnc_ask_answers.json")
OUT = Path("audit/bench/pdnc_ask.json")
LETTERS = "ABCDEFGH"
TAU = 0.9  # ask about quotes the graph believes less than this
K = 4  # candidates offered
LABEL_TAU = 0.99  # write in the speakers the graph believes at least this
BEFORE, AFTER = 2000, 600  # characters of passage around the quote
GAMMAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
FLOORS = (0.01, 0.03, 0.1)

PROMPT = """Here is a passage from a novel. Its quotations are marked [Q1], [Q2] and so on; \
where the speaker of a quotation is already known, the mark names them, as in [Q2: Mary].

---
{passage}
---

Who speaks quotation Q{number}, which begins "{snippet}"?

{options}

Answer with one letter."""


@dataclass(frozen=True, slots=True)
class Question:
    quote: str  # PDNC quote id
    options: tuple[int, ...]  # cast indices, in lettered order
    prompt: str


# ---------------------------------------------------------------- passages


def _line_start(text: str, i: int) -> int:
    j = text.rfind("\n", 0, i)
    return 0 if j < 0 else j + 1


def _line_end(text: str, i: int) -> int:
    j = text.find("\n", i)
    return len(text) if j < 0 else j


def window(book: pd.Book, k: int, before: int = BEFORE, after: int = AFTER) -> tuple[int, int]:
    """Character offsets around quote k, widened to whole lines and whole quotes."""
    q = book.quotes[k]
    a = _line_start(book.text, max(0, q.start - before))
    b = _line_end(book.text, min(len(book.text), q.end + after))
    moved = True
    while moved:
        moved = False
        for other in book.quotes:
            if other.start < a < other.end:
                a, moved = _line_start(book.text, other.start), True
            if other.start < b < other.end:
                b, moved = _line_end(book.text, other.end), True
    return a, b


_OPENING = "\"'\u201c\u2018"


def _mark_at(text: str, start: int, lower: int) -> int:
    """Where a quote's mark goes: before its opening quotation mark, which some
    PDNC releases put inside the span and others just before it."""
    return start - 1 if start > lower and text[start - 1] in _OPENING else start


def render(book: pd.Book, k: int, labels: dict[int, int], a: int, b: int) -> tuple[str, int]:
    """The passage [a, b) with every quote in it marked; returns it and quote k's number.

    ``labels`` maps quote indices to the cast index written into their mark.
    """
    marks: list[tuple[int, str]] = []
    number = 0
    target = 0
    for j, q in enumerate(book.quotes):
        if q.start < a or q.end > b:
            continue
        number += 1
        if j == k:
            target = number
            head = f"[Q{number}: ?]"
        elif j in labels:
            head = f"[Q{number}: {book.cast[labels[j]].name}]"
        else:
            head = f"[Q{number}]"
        marks.append((_mark_at(book.text, q.spans[0][0], a), head))
        marks.extend((_mark_at(book.text, s, a), f"[Q{number}, continued]")
                      for s, _e in q.spans[1:])
    out, pos = [], a
    for at, mark in sorted(marks):
        out.append(book.text[pos:at])
        out.append(mark + " ")
        pos = at
    out.append(book.text[pos:b])
    passage = "".join(out)
    passage = re.sub(r"(?<!\n)\n(?!\n)", " ", passage)  # rejoin hard-wrapped lines
    passage = re.sub(r"\n{3,}", "\n\n", passage)
    passage = re.sub(r"[ \t]{2,}", " ", passage)
    return passage.strip(), target


def describe(c: pd.Character, most: int = 3) -> str:
    others = sorted((a for a in c.aliases if a != c.name), key=lambda a: (-len(a), a))[:most]
    return c.name + (f" (also called {', '.join(others)})" if others else "")


def candidates(book: pd.Book, belief: np.ndarray, k: int = K) -> tuple[int, ...]:
    """The graph's k likeliest speakers, in alphabetical order of their names."""
    top = [int(c) for c in np.argsort(-belief, kind="stable")[:k]]
    return tuple(sorted(top, key=lambda c: (book.cast[c].name.lower(), c)))


def snippet(book: pd.Book, k: int, most: int = 80) -> str:
    a, e = book.quotes[k].spans[0]
    text = " ".join(book.text[a:e].split()).strip('"\u201c\u201d\' ')
    return text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + "..."


def known(belief: Sequence[np.ndarray], label_tau: float = LABEL_TAU) -> dict[int, int]:
    """The speakers the graph is sure of, to be written into their quotes' marks."""
    return {j: int(b.argmax()) for j, b in enumerate(belief) if b.max() >= label_tau}


def question(book: pd.Book, k: int, belief: Sequence[np.ndarray], k_options: int = K,
             labels: dict[int, int] | None = None) -> Question:
    opts = candidates(book, belief[k], k_options)
    a, b = window(book, k)
    labels = known(belief) if labels is None else labels
    passage, number = render(book, k, {j: c for j, c in labels.items() if j != k}, a, b)
    lines = [f"{LETTERS[i]}. {describe(book.cast[c])}" for i, c in enumerate(opts)]
    lines.append(f"{LETTERS[len(opts)]}. Someone else")
    prompt = PROMPT.format(passage=passage, number=number, snippet=snippet(book, k),
                           options="\n".join(lines))
    return Question(book.quotes[k].id, opts, prompt)


def questions(book: pd.Book, belief: Sequence[np.ndarray], tau: float = TAU,
              k_options: int = K) -> list[Question]:
    """One question per quote the graph believes less than tau."""
    labels = known(belief)
    return [question(book, k, belief, k_options, labels) for k in range(len(book.quotes))
            if belief[k].max() < tau]


# ---------------------------------------------------------------- answers


def letter_probs(top: Sequence[tuple[str, float]], n_letters: int) -> list[float] | None:
    """Probabilities of the option letters among one position's likeliest tokens."""
    mass = [0.0] * n_letters
    for token, logprob in top:
        t = token.strip()
        if len(t) == 1 and t in LETTERS[:n_letters]:
            mass[LETTERS.index(t)] += math.exp(logprob)
    total = sum(mass)
    return [m / total for m in mass] if total > 0 else None


def factors(n: int, options: Sequence[int], probs: Sequence[float], gamma: float,
            floor: float) -> np.ndarray:
    """Likelihood factors over the cast from one answer (the last letter is "someone else")."""
    f = np.full(n, probs[-1] + floor)
    for c, q in zip(options, probs[:-1], strict=True):
        f[c] = q + floor
    return f ** gamma


def ask_book(book: pd.Book, llm, tau: float = TAU, k_options: int = K,
             log=None) -> dict[str, dict]:
    reader = pd.Reader(book, pd.PRESETS["full"], "text")
    reader.read(causal=False)
    qs = questions(book, reader.belief, tau, k_options)
    out: dict[str, dict] = {}
    t0 = time.time()
    for i, q in enumerate(qs):
        text, top = llm.ask_logprobs([{"role": "user", "content": q.prompt}], top=10)
        probs = letter_probs(top[0] if top else [], len(q.options) + 1)
        out[q.quote] = {"options": list(q.options), "probs": probs, "reply": text}
        if log and (i + 1) % 200 == 0:
            log(f"{book.name}: {i + 1}/{len(qs)} asked, {time.time() - t0:.0f}s")
    return out


# ---------------------------------------------------------------- scoring


def _extra(book: pd.Book, answers: dict[str, dict], gamma: float,
           floor: float) -> list[np.ndarray | None]:
    n = len(book.cast)
    out: list[np.ndarray | None] = []
    for q in book.quotes:
        a = answers.get(q.id)
        out.append(None if a is None or a["probs"] is None
                   else factors(n, a["options"], a["probs"], gamma, floor))
    return out


def _score_job(job: tuple) -> pd.BookScore:
    name, root, answers, gamma, floor, votes, only, cast = job
    book = pd.with_cast(pd.load_book(root / name, pd._index()), cast)
    v = pd.vote_indices(book, votes) if votes is not None else None
    extra = _extra(book, answers, gamma, floor) if answers else None
    preds = pd.Reader(book, pd.PRESETS["full"], "text").read(causal=False, votes=v, extra=extra)
    return pd.score(book, preds, only=only)


def score_novels(names: Sequence[str], answers: dict[str, dict[str, dict]], gamma: float,
                 floor: float, root: Path = pd.ROOT, votes: dict | None = None,
                 items: dict[str, set[str]] | None = None, pool=None,
                 cast: str = "speaking") -> dict:
    jobs = [(n, root, answers.get(n, {}), gamma, floor, (votes or {}).get(n) if votes else None,
             None if items is None else items.get(n, set()), cast) for n in names]
    scores = list(pool.map(_score_job, jobs)) if pool else [_score_job(j) for j in jobs]
    return pd.summarize(scores)


def model_alone(names: Sequence[str], answers: dict[str, dict[str, dict]],
                root: Path = pd.ROOT, cast: str = "speaking") -> dict:
    """How often the model's likeliest letter is right, on asked quotes in the item set."""
    n = right = in_options = 0
    for name in names:
        book = pd.with_cast(pd.load_book(root / name, pd._index()), cast)
        keep = dict(zip((q.id for q in book.quotes), book.scored(), strict=True))
        for q in book.quotes:
            a = answers.get(name, {}).get(q.id)
            if a is None or a["probs"] is None or not keep[q.id]:
                continue
            gold = book.gold(q)
            n += 1
            in_options += any(c in gold for c in a["options"])
            best = int(np.argmax(a["probs"]))
            right += best < len(a["options"]) and a["options"][best] in gold
    return {"asked_in_item_set": n, "gold_among_options": in_options / n if n else None,
            "model_choice_right": right / n if n else None}


# ---------------------------------------------------------------- command line


def _split(name: str, root: Path) -> list[str]:
    every = sorted(p.name for p in root.iterdir() if (p / "novel_text.txt").exists())
    if name == "dev":
        return [n for n in every if n in pd.SECOND_RELEASE]
    if name == "test":
        return pd.published(root)
    return name.split(",")


def _log(msg: str) -> None:
    print(f"[pdnc-ask] {msg}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dsg.bench.pdnc_ask", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="put the graph's uncertain quotes to a model")
    a.add_argument("--split", default="dev", help="dev, test or comma-separated novels")
    a.add_argument("--model", default="qwen3.5:4b")
    a.add_argument("--host", default="http://localhost:11434")
    a.add_argument("--num-ctx", type=int, default=8192,
                   help="keep equal to other runs on the same server, or it reloads the model")
    a.add_argument("--tau", type=float, default=TAU)
    a.add_argument("--k", type=int, default=K)
    a.add_argument("--answers", type=Path, default=ANSWERS)
    a.add_argument("--cast", choices=("speaking", "full"), default="speaking",
                   help="the characters offered: those who speak (the published protocol's "
                        "candidates) or PDNC's whole list")
    s = sub.add_parser("score", help="tune the answer weight on dev, score the published novels")
    s.add_argument("--answers", type=Path, default=ANSWERS)
    s.add_argument("--votes", default=None, help="an E1 raw file whose oracle-noncausal "
                                                 "replies also vote, as in pdnc_dialogue")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", type=Path, default=OUT)
    for p in (a, s):
        p.add_argument("--root", type=Path, default=pd.ROOT)
    args = ap.parse_args(argv)

    saved = json.loads(args.answers.read_text(encoding="utf-8")) if args.answers.exists() else {}
    if args.cmd == "ask":
        from dsg.bench.llm import BenchLLM

        llm = BenchLLM(args.model, num_ctx=args.num_ctx, host=args.host)
        saved.setdefault("protocol", {"model": args.model, "tau": args.tau, "k": args.k,
                                      "label_tau": LABEL_TAU, "before": BEFORE, "after": AFTER,
                                      "mode": "full", "metadata": "text", "cast": args.cast})
        if saved["protocol"].get("cast", "full") != args.cast:
            raise SystemExit(f"{args.answers} was asked with cast {saved['protocol'].get('cast')}"
                             f"; pass --answers to start a new file")
        saved.setdefault("novels", {})
        for name in _split(args.split, args.root):
            book = pd.with_cast(pd.load_book(args.root / name, pd._index()), args.cast)
            t0, calls = time.time(), llm.calls
            saved["novels"][name] = ask_book(book, llm, args.tau, args.k, log=_log)
            _log(f"{name}: {len(saved['novels'][name])} quotes asked "
                 f"({llm.calls - calls} calls, {llm.hits} cached so far), {time.time() - t0:.0f}s")
            args.answers.parent.mkdir(parents=True, exist_ok=True)
            args.answers.write_text(json.dumps(saved) + "\n", encoding="utf-8")
        return 0

    from concurrent.futures import ProcessPoolExecutor

    answers = saved["novels"]
    cast = (saved.get("protocol") or {}).get("cast", "full")
    dev = [n for n in _split("dev", args.root) if n in answers]
    test = [n for n in _split("test", args.root) if n in answers]
    result: dict = {"protocol": saved.get("protocol"), "dev_novels": dev, "test_novels": test}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:

        def scored(names, answers, gamma=0.0, floor=0.0, **kw):
            return score_novels(names, answers, gamma, floor, args.root, pool=pool, cast=cast,
                                **kw)

        grid = {}
        for g in GAMMAS:
            for f in FLOORS:
                grid[(g, f)] = scored(dev, answers, g, f)["macro"]
                _log(f"dev gamma {g} floor {f}: macro {grid[(g, f)]:.4f}")
        gamma, floor = max(grid, key=lambda gf: (grid[gf], -gf[0]))
        result["chosen"] = {"gamma": gamma, "floor": floor, "dev_graph": scored(dev, {}),
                            "dev_asked": scored(dev, answers, gamma, floor),
                            "grid": {f"{g},{f}": v for (g, f), v in grid.items()}}
        if test:
            runs = {"graph": scored(test, {}),
                    "graph_asked": scored(test, answers, gamma, floor),
                    "model_alone": model_alone(test, answers, args.root, cast)}
            if args.votes:
                from dsg.eval.e1_artifacts import resolve

                votes = pd.load_votes(resolve(args.votes), "oracle-noncausal")
                items = {n: set(v) for n, v in votes.items()}
                runs["graph_votes_e1_items"] = scored(test, {}, votes=votes, items=items)
                runs["graph_votes_asked_e1_items"] = scored(test, answers, gamma, floor,
                                                            votes=votes, items=items)
            result["test"] = runs
            for label, r in runs.items():
                if "macro" in r:
                    _log(f"test {label:28s} macro {r['macro']:.4f} micro {r['micro']:.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Question", "candidates", "factors", "known", "letter_probs", "question",
           "questions", "render", "score_novels", "window"]
