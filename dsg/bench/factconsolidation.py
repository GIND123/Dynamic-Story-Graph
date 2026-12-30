"""FactConsolidation (MemoryAgentBench) through DSG: resolve the stream, then walk it.

The benchmark gives a numbered list of facts, in which a later fact can replace
an earlier one ("the newer fact has the larger serial number"), and asks
single-hop and multi-hop questions whose answers must follow the newest facts
(Hu et al., MemoryAgentBench, ICLR 2026). Published systems put the list, or
retrieved parts of it, in front of a reader model, which must both find the
newest fact and chain the hops.

DSG takes those two jobs apart.

1. **Resolve.** The list is read once, before any question is seen. Every fact
   becomes an assertion in DSG's revision-aware state, and a later fact on the
   same slot closes the earlier one with ``SUPERSEDE``: an update stream
   declares every relation single-valued (``UPDATE_STREAM_SCHEMA``), so the
   calculus, not a reader, decides which value is current.
2. **Walk.** A question is compiled into a path: a start entity named in it and
   the relations to follow from there. The path is walked over believed
   assertions only, and the answer is the value the walk ends on. No outdated
   fact is ever shown to a model, and a hop costs a lookup, not a reading.

Facts are read with bootstrapped sentence patterns. The model extracts a triple
from each fact that no pattern reads yet; each extraction becomes a pattern
("The author of {S} is {O}."), and once two extractions agree on one it reads
every later fact of that shape without a model call. Extraction never sees a
question or an answer.

Scoring is MemoryAgentBench's own substring exact match, reimplemented line for
line from its ``utils/eval_other_utils.py``.

    python -m dsg.bench.factconsolidation --splits sh_6k,mh_6k --model qwen3.5:4b
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
import time
from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from dsg.lexicon import UPDATE_STREAM_SCHEMA, normalize_predicate
from dsg.schemas import Assertion, Certainty
from dsg.store import POLICIES, CandidateAssertion, NarrativeState, PolicyConfig

DATA = Path("data/bench/memoryagentbench/data/Conflict_Resolution-00000-of-00001.parquet")
SPLITS = ("sh_6k", "mh_6k", "sh_32k", "mh_32k", "sh_64k", "mh_64k", "sh_262k", "mh_262k")
OUT = Path("audit/bench/factconsolidation.json")
_FACT = re.compile(r"^(\d+)\. (.*)$", re.M)
_SLOT = re.compile(r"\{([SO])\}")


class Model(Protocol):
    def ask(self, messages: list[dict], *, max_tokens: int = ..., temperature: float = ...,
            seed: int = ..., think: bool = ..., schema: dict | None = ...) -> str: ...


# ---------------------------------------------------------------------- data
@dataclass(frozen=True)
class Split:
    name: str
    facts: tuple[tuple[int, str], ...]
    questions: tuple[str, ...]
    answers: tuple[tuple[str, ...], ...]
    ids: tuple[str, ...]


def parse_facts(context: str) -> list[tuple[int, str]]:
    """The numbered facts of a context, as (serial number, statement)."""
    return [(int(n), text.strip()) for n, text in _FACT.findall(context)]


def load(path: Path = DATA) -> dict[str, Split]:
    """The eight FactConsolidation splits, keyed like ``sh_6k``."""
    try:
        import pandas as pd
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise SystemExit("reading the benchmark parquet needs pandas and pyarrow") from err
    out: dict[str, Split] = {}
    for _, row in pd.read_parquet(path).iterrows():
        meta = row["metadata"]
        name = str(meta["source"]).removeprefix("factconsolidation_")
        out[name] = Split(
            name=name,
            facts=tuple(parse_facts(str(row["context"]))),
            questions=tuple(str(q) for q in row["questions"]),
            answers=tuple(tuple(str(a) for a in golds) for golds in row["answers"]),
            ids=tuple(str(i) for i in meta["qa_pair_ids"]),
        )
    return out


# ------------------------------------------------------------------- scoring
def normalize_answer(text: str) -> str:
    """MemoryAgentBench's answer normalisation, unchanged."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def subem(prediction: str, golds: Iterable[str]) -> bool:
    """Substring exact match: a normalised gold answer inside the normalised prediction."""
    pred = normalize_answer(prediction or "")
    return any(normalize_answer(g) in pred for g in golds)


def entity_key(surface: str) -> str:
    """The name an entity is stored under: case and spacing folded, a final
    full stop dropped ("Apple Inc." and "Apple Inc" are one company)."""
    return " ".join(surface.lower().split()).rstrip(".").strip()


# ------------------------------------------------------------------ patterns
# Words that carry no relation on their own. A pattern needs one word outside
# this list ("author", "married", "citizen") to say which relation it states.
FUNCTION_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "in", "on",
    "at", "to", "for", "by", "with", "from", "and", "or", "as", "it", "its", "this", "that",
    "these", "those", "has", "have", "had", "s",
})

def skeleton_of(statement: str, subject: str, obj: str) -> tuple[str, str] | None:
    """The sentence pattern a triple was read from, as (skeleton, slot order).

    The skeleton is the statement with the subject and the object replaced by
    ``{}``; the order says which comes first ("SO" or "OS"). ``None`` when either
    does not occur exactly once, they overlap or touch, or the pattern's fixed
    text is only function words: "The {} is {}." would read any statement of
    that shape, whatever relation it states, and one such pattern would take
    over every fact that more specific patterns should read.
    """
    subject, obj = subject.strip(), obj.strip()
    if not subject or not obj or statement.count(subject) != 1 or statement.count(obj) != 1:
        return None
    s0, o0 = statement.index(subject), statement.index(obj)
    s1, o1 = s0 + len(subject), o0 + len(obj)
    if s0 < o1 and o0 < s1:
        return None
    (a0, a1), (b0, b1) = sorted(((s0, s1), (o0, o1)))
    if not statement[a1:b0].strip():
        return None
    skeleton = statement[:a0] + "{}" + statement[a1:b0] + "{}" + statement[b1:]
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", skeleton.replace("{}", " "))}
    if not words - FUNCTION_WORDS:
        return None
    return skeleton, "SO" if s0 < o0 else "OS"


def _compile(skeleton: str, order: str, greedy: bool) -> re.Pattern[str]:
    first, middle, last = skeleton.split("{}")
    a, b = order[0], order[1]
    lazy = "" if greedy else "?"
    return re.compile(
        "^" + re.escape(first) + f"(?P<{a}>.+{lazy})" + re.escape(middle)
        + f"(?P<{b}>.+?)" + re.escape(last) + "$"
    )


@dataclass
class Pattern:
    """One sentence shape, the relation it states, and the evidence for it."""

    skeleton: str
    relation_id: str  # what the store is given; it normalises it to ``predicate``
    predicate: str
    orders: Counter = field(default_factory=Counter)
    labels: Counter = field(default_factory=Counter)
    reads: int = 0
    # Which slot is the subject, decided for the pattern as a whole (``orient``);
    # until then, the order most extractions gave.
    decided: str | None = None

    @property
    def support(self) -> int:
        return sum(self.orders.values())

    @property
    def order(self) -> str:
        if self.decided is not None:
            return self.decided
        return self.orders.most_common(1)[0][0] if self.orders else "SO"

    def form(self) -> str:
        """The pattern with its slots named A and B, in sentence order."""
        return self.skeleton.replace("{}", "A", 1).replace("{}", "B", 1)

    @property
    def label(self) -> str:
        return self.labels.most_common(1)[0][0] if self.labels else ""

    @property
    def specificity(self) -> int:
        return len(self.skeleton.replace("{}", ""))

    def relation(self) -> str:
        """The pattern as a relation description, with X the subject and Y the object."""
        a, b = ("X", "Y") if self.order == "SO" else ("Y", "X")
        return self.skeleton.replace("{}", a, 1).replace("{}", b, 1)

    def read(self, statement: str) -> tuple[str, str] | None:
        """(subject, object) when the statement has this shape in exactly one way."""
        lazy = _compile(self.skeleton, self.order, greedy=False).match(statement)
        if lazy is None:
            return None
        greedy = _compile(self.skeleton, self.order, greedy=True).match(statement)
        if greedy is None or (lazy["S"], lazy["O"]) != (greedy["S"], greedy["O"]):
            return None
        subject, obj = lazy["S"].strip(), lazy["O"].strip()
        return (subject, obj) if subject and obj else None


class Grammar:
    """The patterns bootstrapped so far. A pattern reads statements on its own
    once ``min_support`` extractions have produced it."""

    def __init__(self, min_support: int = 2) -> None:
        self.min_support = min_support
        self.patterns: dict[str, Pattern] = {}
        self._predicates: set[str] = set()

    def observe(self, skeleton: str, order: str, label: str) -> Pattern:
        pattern = self.patterns.get(skeleton)
        if pattern is None:
            pattern = Pattern(skeleton, *self._relation_for(skeleton))
            self.patterns[skeleton] = pattern
        pattern.orders[order] += 1
        if label:
            pattern.labels[label.strip().lower()] += 1
        return pattern

    def _relation_for(self, skeleton: str) -> tuple[str, str]:
        slug = re.sub(r"[^a-z]+", "_", skeleton.lower().replace("{}", " x ")).strip("_")
        raw = f"kb_{slug}"[:80]
        while normalize_predicate(raw) in self._predicates:
            raw += "_b"
        predicate = normalize_predicate(raw)
        if not predicate.startswith("other:"):  # pragma: no cover - guarded by the kb_ prefix
            raise AssertionError(f"pattern predicate {predicate!r} collides with the lexicon")
        self._predicates.add(predicate)
        return raw, predicate

    def active(self, min_support: int | None = None) -> list[Pattern]:
        floor = self.min_support if min_support is None else min_support
        ready = [p for p in self.patterns.values() if p.support >= floor]
        return sorted(ready, key=lambda p: (-p.specificity, p.skeleton))

    def read(self, statement: str, min_support: int | None = None
             ) -> tuple[Pattern, str, str] | None:
        for pattern in self.active(min_support):
            hit = pattern.read(statement)
            if hit is not None:
                return pattern, hit[0], hit[1]
        return None

    def by_predicate(self) -> dict[str, Pattern]:
        return {p.predicate: p for p in self.patterns.values()}


# ---------------------------------------------------------------- extraction
EXTRACT_PROMPT = "\n".join([
    "Each numbered statement below states one fact. For each statement, give its subject, "
    "its relation and its object.",
    "",
    "- Copy the subject and the object exactly as they are written in the statement, "
    "character for character.",
    "- The subject is the entity the fact is about; the object is the value the fact gives it.",
    '- Name the relation with a short lowercase phrase, such as "place of birth" or "author".',
    "",
    "Examples:",
    'The mayor of Springfield is Joe Quimby. -> subject "Springfield", relation "mayor", '
    'object "Joe Quimby"',
    "Marie Curie's doctoral advisor is Gabriel Lippmann. -> subject \"Marie Curie\", "
    'relation "doctoral advisor", object "Gabriel Lippmann"',
    'Lake Baikal is located in the country of Russia. -> subject "Lake Baikal", '
    'relation "country", object "Russia"',
    "",
    "Statements:",
    "{statements}",
    "",
    'Reply in JSON, with one entry per statement: {{"triples": [{{"id": <statement number>, '
    '"subject": "...", "relation": "...", "object": "..."}}]}}',
])

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {"triples": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "subject": {"type": "string"},
                       "relation": {"type": "string"}, "object": {"type": "string"}},
        "required": ["id", "subject", "relation", "object"]}}},
    "required": ["triples"],
}


def extraction_messages(batch: Sequence[tuple[int, str]]) -> list[dict]:
    lines = "\n".join(f"{serial}. {text}" for serial, text in batch)
    return [{"role": "user", "content": EXTRACT_PROMPT.format(statements=lines)}]


_QUOTES = "\"'\u201c\u201d\u2018\u2019\u00ab\u00bb"


def _unquote(text: str) -> str:
    """A name without the quotation marks a model sometimes wraps it in."""
    text = text.strip()
    while len(text) > 1 and text[0] in _QUOTES and text[-1] in _QUOTES:
        text = text[1:-1].strip()
    return text


def parse_extraction(raw: str) -> dict[int, tuple[str, str, str]]:
    """{serial: (subject, relation label, object)} from the model's JSON."""
    try:
        rows = json.loads(raw).get("triples", [])
    except (json.JSONDecodeError, AttributeError):
        return {}
    out: dict[int, tuple[str, str, str]] = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            serial = int(row["id"])
            subject, label, obj = (_unquote(str(row[k])) for k in ("subject", "relation", "object"))
        except (KeyError, TypeError, ValueError):
            continue
        if subject and obj:
            out[serial] = (subject, label, obj)
    return out


@dataclass(frozen=True)
class Triple:
    serial: int
    statement: str
    subject: str
    relation_id: str  # given to the store
    predicate: str    # the store's normalised name for it, used for lookups
    object: str
    source: str  # "pattern" or "model"


@dataclass
class Extraction:
    triples: list[Triple]
    grammar: Grammar
    unread: list[tuple[int, str]]
    model_calls: int
    statements_to_model: int
    orient_calls: int = 0
    patterns_absorbed: int = 0


ORIENT_PROMPT = "\n".join([
    "In a list of facts, every statement has a form like the one below, where A and B "
    "stand for names. A newer statement can replace an older one: it gives a new value to "
    "the same thing.",
    "",
    "Examples:",
    '"The mayor of A is B.": a newer statement gives the same city A a new mayor, so A '
    "stays the same.",
    '"A is the mayor of B.": a newer statement gives the same city B a new mayor, so B '
    "stays the same.",
    "",
    'Form: "{form}"',
    "When a statement of this form is replaced by a newer one, which part stays the same, "
    "A or B?",
    'Reply in JSON: {{"same": "A"}} or {{"same": "B"}}',
])

ORIENT_SCHEMA = {"type": "object", "properties": {"same": {"type": "string",
                                                           "enum": ["A", "B"]}},
                 "required": ["same"]}


def orient(grammar: Grammar, llm: Model | None, how: str = "surface") -> int:
    """Decide each pattern's subject once, for the pattern rather than per fact.

    In an update stream the subject is what a replacing fact keeps: "The
    chairperson of Fatah is X" is replaced by a newer chairperson *of Fatah*,
    and a slot keyed on the wrong side never sees its updates. Per-statement
    extraction gets this wrong when a statement reads either way (a person
    "is chairperson of" an organisation).

    ``surface`` (the default) takes the slot named first as the subject, as
    verbalised knowledge-base facts do ("The capital of {France} is {Paris}",
    "{Joe Hockey} works in the field of {economics}"); it needs no model.
    ``model`` asks the model once per pattern which slot a newer fact keeps;
    it is kept as an ablation, because a 4B model answers this unreliably.
    Returns the number of model calls.
    """
    if how == "surface":
        for pattern in grammar.patterns.values():
            pattern.decided = "SO"
        return 0
    if how != "model" or llm is None:
        raise ValueError(f"unknown orientation {how!r}")
    calls = 0
    for pattern in grammar.patterns.values():
        messages = [{"role": "user", "content": ORIENT_PROMPT.format(form=pattern.form())}]
        calls += 1
        try:
            same = json.loads(llm.ask(messages, max_tokens=20, schema=ORIENT_SCHEMA))["same"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if same in ("A", "B"):
            pattern.decided = "SO" if same == "A" else "OS"
    return calls


def _slot_words(pattern: Pattern, statements: Iterable[str]) -> list[tuple[str, str]]:
    """What each slot of ``pattern`` holds in each statement, in sentence order."""
    rx = _compile(pattern.skeleton, "SO", greedy=False)
    return [(m["S"], m["O"]) for m in map(rx.match, statements) if m is not None]


def absorb_affixes(grammar: Grammar, facts: Sequence[tuple[int, str]], min_reads: int = 3
                   ) -> int:
    """Move a word that every reading of a slot shares into the pattern's text.

    One extraction can carry a word of a sentence's fixed text into a slot:
    from "The name of the current head of the Japan government is Shinzō Abe."
    the subject "Japan government" gives the pattern "The name of the current
    head of the {} is {}.", which files the fact under "japan government",
    never under "japan", so no walk from Japan finds it. When every statement a
    pattern reads (at least ``min_reads``) has the same lowercase word at the
    same end of a slot, the word belongs to the pattern, not to the entities.
    Returns the number of patterns changed.
    """
    changed = 0
    for _ in range(3):
        reads: dict[str, list[str]] = {}
        for _serial, text in facts:
            hit = grammar.read(text)
            if hit is not None:
                reads.setdefault(hit[0].skeleton, []).append(text)
        moved = False
        for skeleton, texts in reads.items():
            if len(texts) < min_reads:
                continue
            pattern = grammar.patterns[skeleton]
            slots = _slot_words(pattern, texts)
            first, middle, last = skeleton.split("{}")
            new_skeleton = None
            for slot in (0, 1):
                words = [v[slot].split() for v in slots]
                if len(words) < min_reads or any(len(w) < 2 for w in words):
                    continue
                tail, head = {w[-1] for w in words}, {w[0] for w in words}
                parts = [first, middle, last]
                if len(tail) == 1 and re.fullmatch(r"[a-z]+", next(iter(tail))):
                    parts[slot + 1] = f" {next(iter(tail))}" + parts[slot + 1]
                elif len(head) == 1 and re.fullmatch(r"[a-z]+", next(iter(head))):
                    parts[slot] = parts[slot] + f"{next(iter(head))} "
                else:
                    continue
                new_skeleton = "{}".join(parts)
                break
            if new_skeleton is None or new_skeleton in grammar.patterns:
                continue
            fresh = Pattern(new_skeleton, *grammar._relation_for(new_skeleton))
            fresh.orders, fresh.labels, fresh.decided = (pattern.orders, pattern.labels,
                                                         pattern.decided)
            del grammar.patterns[skeleton]
            grammar.patterns[new_skeleton] = fresh
            changed += 1
            moved = True
        if not moved:
            break
    return changed


def extract(facts: Sequence[tuple[int, str]], llm: Model, batch_size: int = 20,
            min_support: int = 2, max_tokens: int = 2000,
            orientation: str = "surface") -> Extraction:
    """Read every fact into a triple, calling the model only on facts no
    pattern reads yet. Question-blind: it sees the fact list and nothing else."""
    grammar = Grammar(min_support)
    by_model: dict[int, tuple[str, str, str]] = {}
    calls = sent = 0

    def ask(batch: list[tuple[int, str]]) -> None:
        nonlocal calls, sent
        calls += 1
        sent += len(batch)
        got = parse_extraction(llm.ask(extraction_messages(batch), max_tokens=max_tokens,
                                       schema=EXTRACT_SCHEMA))
        for serial, text in batch:
            if serial not in got:
                continue
            subject, label, obj = got[serial]
            by_model[serial] = got[serial]
            shape = skeleton_of(text, subject, obj)
            if shape is not None:
                grammar.observe(shape[0], shape[1], label)

    queue = deque(facts)
    while queue:
        batch: list[tuple[int, str]] = []
        while queue and len(batch) < batch_size:
            serial, text = queue.popleft()
            if grammar.read(text) is None:
                batch.append((serial, text))
        if batch:
            ask(batch)
    # One more pass for facts the model skipped and no pattern reads.
    missed = [(s, t) for s, t in facts if s not in by_model and grammar.read(t) is None]
    for i in range(0, len(missed), batch_size):
        ask(missed[i:i + batch_size])
    absorbed = absorb_affixes(grammar, facts)
    orient_calls = orient(grammar, llm, orientation)

    triples: list[Triple] = []
    unread: list[tuple[int, str]] = []
    for serial, text in facts:
        # A pattern with enough support first; then any pattern an extraction
        # produced, which beats a model triple whose spans gave no pattern.
        hit = grammar.read(text) or grammar.read(text, min_support=1)
        if hit is not None:
            pattern, subject, obj = hit
            pattern.reads += 1
            triples.append(Triple(serial, text, subject, pattern.relation_id, pattern.predicate,
                                  obj, "pattern"))
            continue
        if serial in by_model:
            subject, label, obj = by_model[serial]
            shape = skeleton_of(text, subject, obj)
            if shape is not None:
                pattern = grammar.patterns[shape[0]]
                if shape[1] != pattern.order:
                    subject, obj = obj, subject
                relation_id = pattern.relation_id
            else:
                relation_id = "kb_label_" + re.sub(r"[^a-z]+", "_", label.lower()).strip("_")
            triples.append(Triple(serial, text, subject, relation_id,
                                  normalize_predicate(relation_id), obj, "model"))
            continue
        unread.append((serial, text))
    return Extraction(triples, grammar, unread, calls, sent, orient_calls, absorbed)


# --------------------------------------------------------------------- state
class KnowledgeState(NarrativeState):
    """DSG's store with a slot index, for thousands of facts.

    The calculus, the classifier and the log are the store's own; only the
    lookup of a slot's live values is indexed. Entities are stored under exact
    names (``entity_key``), so no merge ever happens and the index never needs
    repointing.
    """

    def __init__(self, policy: PolicyConfig) -> None:
        super().__init__(policy, schema=UPDATE_STREAM_SCHEMA)
        self._slots: dict[tuple[str, str], list[Assertion]] = {}

    def _assert_new(self, subject, predicate, obj, cand, record=True, rule=""):  # type: ignore[override]
        a = super()._assert_new(subject, predicate, obj, cand, record=record, rule=rule)
        self._slots.setdefault((subject, predicate), []).append(a)
        return a

    def live_on_slot(self, subject: str, predicate: str) -> list[Assertion]:
        return [a for a in self._slots.get((subject, predicate), ()) if a.live]

    def history(self, subject: str, predicate: str) -> list[Assertion]:
        """Every value the slot has held, oldest first."""
        return list(self._slots.get((subject, predicate), ()))

    def subjects(self) -> set[str]:
        return {s for s, _ in self._slots}

    def relations_of(self, subject: str) -> list[str]:
        return [p for (s, p), group in self._slots.items()
                if s == subject and any(a.live for a in group)]

    def _repoint(self, old: str, new: str) -> set[tuple[str, str]]:  # pragma: no cover
        raise NotImplementedError("a knowledge state stores exact names and never merges")


def build_state(triples: Iterable[Triple], policy: str = "dsg-full") -> KnowledgeState:
    """Apply the facts in serial order; a later fact on a slot supersedes."""
    state = KnowledgeState(POLICIES[policy])
    for t in sorted(triples, key=lambda t: t.serial):
        state.step(t.serial, t.serial)
        state.apply_assertion(CandidateAssertion(
            subject=entity_key(t.subject), predicate=t.relation_id, object=t.object,
            certainty=Certainty.NARRATED, evidence=t.statement, confidence=0.9,
        ))
    return state


# ----------------------------------------------------------------- questions
COMPILE_PROMPT = "\n".join([
    "A knowledge base holds facts of the following kinds. In each, X is the subject and Y is "
    "the value it has:",
    "",
    "{relations}",
    "",
    "Turn the question below into a walk through the knowledge base. The walk starts at an "
    "entity named in the question and follows one fact per step, from X to Y; the Y of each "
    "step is the X of the next, and the Y of the last step is the answer.",
    "",
    'First write the steps in words, innermost first: a question about "the A of the B of C" '
    "starts at C, then finds the B of C, then the A of that. Then give the relation id of "
    "each step. A question about a single fact has one step.",
    "",
    'Example, with relations P1: "The mayor of X is Y.", P2: "X was educated at Y." and '
    'P3: "X is located in the country of Y.":',
    "Question: In which country is the university attended by the mayor of Springfield?",
    '{{"start": "Springfield", "steps": ["the mayor of Springfield", "the university that '
    'mayor was educated at", "the country that university is located in"], '
    '"path": ["P1", "P2", "P3"]}}',
    "",
    "Question: {question}",
    'Reply in JSON: {{"start": "<the entity, as written in the question>", '
    '"steps": [<one phrase per step>], "path": [<relation ids, first step first>]}}',
])


def relation_menu(grammar: Grammar, predicates: Iterable[str]) -> list[tuple[str, Pattern]]:
    """The relations a question may use, with short ids, sorted by description
    so that two fact lists with the same relations give the same prompt."""
    patterns = grammar.by_predicate()
    used = sorted({patterns[p].relation(): patterns[p] for p in predicates
                   if p in patterns}.items())
    return [(f"R{i}", p) for i, (_, p) in enumerate(used, 1)]


def compile_messages(question: str, menu: Sequence[tuple[str, Pattern]]) -> list[dict]:
    relations = "\n".join(f"{rid}: {p.relation()}" for rid, p in menu)
    return [{"role": "user",
             "content": COMPILE_PROMPT.format(relations=relations, question=question)}]


def compile_schema(menu: Sequence[tuple[str, Pattern]], max_hops: int = 5) -> dict:
    return {
        "type": "object",
        "properties": {
            "start": {"type": "string"},
            "steps": {"type": "array", "minItems": 1, "maxItems": max_hops,
                      "items": {"type": "string"}},
            "path": {"type": "array", "minItems": 1, "maxItems": max_hops,
                     "items": {"type": "string", "enum": [rid for rid, _ in menu]}},
        },
        "required": ["start", "steps", "path"],
    }


def parse_compiled(raw: str, menu: Sequence[tuple[str, Pattern]]
                   ) -> tuple[str, list[str]] | None:
    """(start entity, predicates) or None when the reply is not a usable path."""
    ids = {rid: p.predicate for rid, p in menu}
    try:
        data = json.loads(raw)
        start = _unquote(str(data["start"]))
        path = [ids[str(r)] for r in data["path"]]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return (start, path) if start and path else None


class Names:
    """The entities the state holds facts about, for finding a question's start."""

    def __init__(self, state: KnowledgeState) -> None:
        self.subjects = state.subjects()

    def in_question(self, question: str) -> list[str]:
        """Subjects named in the question, longest first (whole words only)."""
        q = " ".join(question.lower().split())
        found = []
        for name in self.subjects:
            at = q.find(name)
            while at >= 0:
                before = q[at - 1] if at > 0 else " "
                after = q[at + len(name)] if at + len(name) < len(q) else " "
                if not before.isalnum() and not after.isalnum():
                    found.append(name)
                    break
                at = q.find(name, at + 1)
        return sorted(found, key=lambda n: (-len(n), n))


@dataclass
class Walk:
    answer: str | None
    nodes: list[str]
    failed_at: int | None = None


def walk(state: KnowledgeState, start: str, path: Sequence[str]) -> Walk:
    """Follow the path over believed assertions only."""
    node, nodes = start, [start]
    answer: str | None = None
    for i, predicate in enumerate(path):
        live = state.live_on_slot(node, predicate)
        if not live:
            return Walk(None, nodes, failed_at=i)
        current = max(live, key=lambda a: a.d_open)
        answer = current.object
        nodes.append(answer)
        node = entity_key(answer)
    return Walk(answer, nodes)


def reachable_with_history(state: KnowledgeState, start: str, path: Sequence[str],
                           limit: int = 256) -> set[str]:
    """Every answer the path reaches if any slot on it may take any value it
    ever held. Used only to audit misses: a gold answer reachable this way but
    not by the believed walk follows a fact the stream later replaced."""
    frontier = {start}
    answers: set[str] = set()
    for predicate in path:
        answers = set()
        for node in frontier:
            for a in state.history(node, predicate):
                answers.add(a.object)
        frontier = {entity_key(v) for v in answers}
        if not frontier or len(frontier) > limit:
            break
    return answers


@dataclass
class Prediction:
    id: str
    question: str
    golds: tuple[str, ...]
    prediction: str
    correct: bool
    method: str
    start: str = ""
    relations: list[str] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)
    attempts: int = 0
    gold_follows_replaced_fact: bool = False
    repair: str = ""
    want: str = ""


def choose_start(proposed: str, names: Names, question: str, first: str,
                 state: KnowledgeState) -> list[str]:
    """Start candidates, best first: the model's entity if the state knows it,
    then names found in the question; those with the path's first relation
    come before those without."""
    cands = []
    key = entity_key(proposed)
    if key in names.subjects:
        cands.append(key)
    cands.extend(n for n in names.in_question(question) if n not in cands)
    return sorted(cands, key=lambda n: not state.live_on_slot(n, first))


STEP_PROMPT = "\n".join([
    "A question is answered by walking through a knowledge base, one fact at a time.",
    "",
    "Question: {question}",
    "Walked so far: {walked}",
    "",
    'The knowledge base has these kinds of facts about "{node}", which is X in each:',
    "{relations}",
    "",
    "{instruction}",
    'Reply in JSON: {{"next": "<an id from the list>"}}',
])


def step_messages(question: str, walked: str, node: str,
                  options: Sequence[tuple[str, Pattern]], allow_done: bool) -> list[dict]:
    relations = "\n".join(f"{rid}: {p.relation()}" for rid, p in options)
    instruction = "Which of these should the walk follow next to answer the question?"
    if allow_done:
        instruction += ' If the walk has already reached the answer, reply "DONE".'
    return [{"role": "user", "content": STEP_PROMPT.format(
        question=question, walked=walked, node=node, relations=relations,
        instruction=instruction)}]


def guided_walk(question: str, state: KnowledgeState, start: str, plan: Sequence[str],
                menu: Sequence[tuple[str, Pattern]], llm: Model, max_hops: int = 5,
                ) -> tuple[Walk, list[str], int] | None:
    """Repair a plan whose walk failed: where a planned relation is missing at
    the node reached, the model chooses among the relations that node has.

    Every step still follows a believed assertion, so the repair can change
    which fact is read, never what a fact says. Returns the walk, the
    predicates followed and the number of model calls, or None.
    """
    ids = {p.predicate: rid for rid, p in menu}
    by_id = dict(menu)
    node, nodes, used, calls = start, [start], [], 0
    walked = start
    answer: str | None = None
    for hop in range(min(max_hops, len(plan))):
        planned = plan[hop]
        if state.live_on_slot(node, planned):
            predicate = planned
        else:
            options = sorted(((ids[p], by_id[ids[p]]) for p in state.relations_of(node)
                              if p in ids), key=lambda o: int(o[0][1:]))
            if not options:
                return None
            if len(options) == 1 and hop == 0:
                predicate = options[0][1].predicate
            else:
                choices = [rid for rid, _ in options] + (["DONE"] if hop > 0 else [])
                schema = {"type": "object", "properties": {"next": {"type": "string",
                          "enum": choices}}, "required": ["next"]}
                calls += 1
                raw = llm.ask(step_messages(question, walked, nodes[-1], options, hop > 0),
                              max_tokens=20, schema=schema)
                try:
                    choice = json.loads(raw)["next"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    return None
                if choice == "DONE":
                    break
                if choice not in by_id:
                    return None
                predicate = by_id[choice].predicate
        current = max(state.live_on_slot(node, predicate), key=lambda a: a.d_open)
        answer = current.object
        used.append(predicate)
        nodes.append(answer)
        walked += f" -> [{by_id[ids[predicate]].relation()}] -> {answer}"
        node = entity_key(answer)
    if answer is None:
        return None
    return Walk(answer, nodes), used, calls


@dataclass
class Answered:
    walk: Walk
    start: str
    path: list[str]
    attempts: int
    method: str  # "walk", "guided" or "resampled"
    step_calls: int = 0
    repair: str = ""  # "", "stopped", "extended", "replaced" (see repair_kind)
    want: str = ""  # the kind of answer the question asks for, when it was asked


# ------------------------------------------------------------- answer kinds
# What a walk must end on. A compiled plan can stop a step short (asked for
# "the capital of the country where the sport of X originated", it walks to
# the country) or go a step past the answer (asked "which country was
# basketball created in", it walks on to that country's capital). The value of
# each relation has a kind, and so does the answer to each question; a walk
# whose last value is not of the kind the question asks for is repaired.
KINDS = ("person or organization", "city or town", "country", "continent", "language",
         "sport", "position in a sport", "occupation", "religion", "field, genre or style",
         "creative work", "other")
KIND_SCHEMA = {"type": "object",
               "properties": {"kind": {"type": "string", "enum": list(KINDS)}},
               "required": ["kind"]}
# A small model labels a relation reliably from values it takes ("Israel;
# Canada; Japan" are countries), not from its wording alone; and a question
# reliably once it first copies the words naming what is asked for ("Which
# country does the CEO of Twitter hold citizenship of?" asks for a country,
# not the person it names). Both prompts were revised on the 6K lists.
RELATION_KIND_PROMPT = "\n".join([
    'A knowledge base holds facts of the form "{relation}". Some of the values Y takes: '
    "{values}.",
    "What kind of thing is Y?",
    "",
    "Kinds: {kinds}.",
    'Reply in JSON: {{"kind": "<one of the kinds>"}}',
])
QUESTION_KIND_PROMPT = "\n".join([
    "Read the question and decide what kind of thing its answer is.",
    "",
    "Question: {question}",
    "",
    "First copy the words of the question that name the thing it asks for (for example "
    '"capital city", "country", "language", "founder"), then give the kind of that thing.',
    "",
    "Kinds: {kinds}.",
    'Reply in JSON: {{"asks_for": "<words from the question>", "kind": "<one of the kinds>"}}',
])
QUESTION_KIND_SCHEMA = {"type": "object",
                        "properties": {"asks_for": {"type": "string"},
                                       "kind": {"type": "string", "enum": list(KINDS)}},
                        "required": ["asks_for", "kind"]}
CHOOSE_PROMPT = "\n".join([
    "A question is answered by walking through a knowledge base, one fact at a time.",
    "",
    "Question: {question}",
    "",
    "Candidate walks:",
    "{walks}",
    "",
    "Which walk ends at the answer to the question?",
    'Reply in JSON: {{"walk": "<the letter of the walk>"}}',
])


class Kinds:
    """The kind of each relation's value and of each question's answer.

    Asked of the model once per relation, shown up to five values the
    relation takes in the state, and once per question; "other" and
    unreadable replies count as unknown, and an unknown kind never triggers a
    repair.
    """

    def __init__(self, llm: Model, values: dict[str, list[str]] | None = None) -> None:
        self.llm = llm
        self.values = values or {}
        self._relations: dict[str, str | None] = {}
        self.calls = 0

    def _ask(self, content: str, schema: dict = KIND_SCHEMA) -> str | None:
        self.calls += 1
        raw = self.llm.ask([{"role": "user", "content": content}], max_tokens=60,
                           schema=schema)
        try:
            kind = json.loads(raw)["kind"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
        return kind if kind in KINDS and kind != "other" else None

    def relation(self, pattern: Pattern) -> str | None:
        text = pattern.relation()
        if text not in self._relations:
            examples = self.values.get(pattern.predicate, [])[:5]
            self._relations[text] = self._ask(RELATION_KIND_PROMPT.format(
                relation=text, values="; ".join(examples) or "(none)",
                kinds=", ".join(KINDS))) if examples else None
        return self._relations[text]

    def question(self, question: str) -> str | None:
        return self._ask(QUESTION_KIND_PROMPT.format(question=question, kinds=", ".join(KINDS)),
                         QUESTION_KIND_SCHEMA)


def describe_walk(nodes: Sequence[str], path: Sequence[str],
                  by_predicate: dict[str, Pattern]) -> str:
    text = nodes[0]
    for predicate, value in zip(path, nodes[1:], strict=True):
        rel = by_predicate[predicate].relation() if predicate in by_predicate else predicate
        text += f" -> [{rel}] -> {value}"
    return text


def kind_repairs(state: KnowledgeState, path: Sequence[str], nodes: Sequence[str], want: str,
                 kind_of) -> tuple[str, list[tuple[list[str], list[str]]]]:
    """Walks that end on a value of the wanted kind, as (path, nodes) pairs.

    If an earlier step reached the wanted kind, the walk went past the answer
    and stops there (the last such step). Otherwise every walk one step longer
    whose last value is of the wanted kind ("extended"), and every walk whose
    last step is replaced by one of the wanted kind ("replaced").
    """
    kinds = [kind_of(p) for p in path]
    for i in range(len(path) - 2, -1, -1):
        if kinds[i] == want:
            return "stopped", [(list(path[:i + 1]), list(nodes[:i + 2]))]
    found: list[tuple[str, list[str], list[str]]] = []
    for how, base_path, base_nodes in (("extended", list(path), list(nodes)),
                                       ("replaced", list(path[:-1]), list(nodes[:-1]))):
        key = entity_key(base_nodes[-1])
        for predicate in state.relations_of(key):
            if kind_of(predicate) != want or (how == "replaced" and predicate == path[-1]):
                continue
            current = max(state.live_on_slot(key, predicate), key=lambda a: a.d_open)
            found.append((how, base_path + [predicate], base_nodes + [current.object]))
    hows = {h for h, _, _ in found}
    return ("+".join(sorted(hows)) if hows else ""), [(p, n) for _, p, n in found]


def repair_kind(question: str, state: KnowledgeState, got: Answered, kinds: Kinds,
                by_predicate: dict[str, Pattern], llm: Model, max_choices: int = 8
                ) -> tuple[Answered, int]:
    """Make the walk end on the kind of thing the question asks for.

    A single repair is taken; when several fit, the model chooses among the
    repaired walks, each shown in full. The walk as compiled is not offered
    back: on the 6K lists a 4B model chose the first-listed walk whatever it
    was, and the kind labels were the more reliable signal. Returns the answer
    and the model calls made beyond the kind questions.
    """
    def kind_of(predicate: str) -> str | None:
        return kinds.relation(by_predicate[predicate]) if predicate in by_predicate else None

    last = kind_of(got.path[-1]) if got.path else None
    if last is None:
        return got, 0
    want = kinds.question(question)
    if want is None:
        return got, 0
    got.want = want
    if last == want:
        return got, 0
    _how, candidates = kind_repairs(state, got.path, got.walk.nodes, want, kind_of)
    if not candidates:
        return got, 0
    calls, pick = 0, 0
    if len(candidates) > 1:
        candidates = candidates[:max_choices]
        letters = [chr(ord("A") + i) for i in range(len(candidates))]
        walks = "\n".join(f"{c}: {describe_walk(n, p, by_predicate)}"
                          for c, (p, n) in zip(letters, candidates, strict=True))
        schema = {"type": "object", "properties": {"walk": {"type": "string", "enum": letters}},
                  "required": ["walk"]}
        calls = 1
        raw = llm.ask([{"role": "user", "content": CHOOSE_PROMPT.format(
            question=question, walks=walks)}], max_tokens=20, schema=schema)
        try:
            pick = letters.index(json.loads(raw)["walk"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return got, calls
    path, nodes = candidates[pick]
    how = ("stopped" if len(path) < len(got.path) else
           "extended" if len(path) > len(got.path) else "replaced")
    return Answered(Walk(nodes[-1], nodes), got.start, path, got.attempts, got.method,
                    got.step_calls + calls, how, want), calls


def answer(question: str, state: KnowledgeState, names: Names,
           menu: Sequence[tuple[str, Pattern]], llm: Model, retries: int = 4,
           think: bool = False, kinds: Kinds | None = None) -> tuple[Answered | None, int]:
    """Compile and walk. A failed walk is first repaired step by step, then
    other compilations are sampled; with ``kinds``, a walk that ends on the
    wrong kind of thing is repaired (``repair_kind``). Returns the answer and
    the attempts made."""
    got, attempts = _compile_and_walk(question, state, names, menu, llm, retries, think)
    if got is not None and kinds is not None:
        got, _ = repair_kind(question, state, got, kinds, {p.predicate: p for _, p in menu},
                             llm)
    return got, attempts


def _compile_and_walk(question: str, state: KnowledgeState, names: Names,
                      menu: Sequence[tuple[str, Pattern]], llm: Model, retries: int,
                      think: bool) -> tuple[Answered | None, int]:
    messages = compile_messages(question, menu)
    schema = compile_schema(menu)
    attempts = 0
    for k in range(retries + 1):
        attempts += 1
        raw = llm.ask(messages, max_tokens=4096 if think else 320,
                      temperature=0.0 if k == 0 else 0.7, seed=k, think=think, schema=schema)
        parsed = parse_compiled(raw, menu)
        if parsed is None:
            continue
        proposed, path = parsed
        starts = choose_start(proposed, names, question, path[0], state)
        for start in starts:
            result = walk(state, start, path)
            if result.answer is not None:
                return Answered(result, start, path, attempts,
                                "walk" if k == 0 else "resampled"), attempts
        if k == 0 and starts:
            repaired = guided_walk(question, state, starts[0], path, menu, llm)
            if repaired is not None:
                w, used, calls = repaired
                return Answered(w, starts[0], used, attempts, "guided", calls), attempts
    return None, attempts


def run_split(split: Split, llm: Model, policy: str = "dsg-full", limit: int | None = None,
              retries: int = 4, think: bool = False, orientation: str = "surface",
              kind_check: bool = True) -> dict:
    t0 = time.time()
    ext = extract(split.facts, llm, orientation=orientation)
    t_extract = time.time() - t0
    print(f"[factconsolidation] {split.name}: {len(ext.triples)} facts read "
          f"({ext.model_calls} extraction calls), {len(ext.unread)} unread",
          file=sys.stderr, flush=True)
    state = build_state(ext.triples, policy)
    names = Names(state)
    menu = relation_menu(ext.grammar, (t.predicate for t in ext.triples))
    by_predicate = ext.grammar.by_predicate()
    examples: dict[str, list[str]] = {}
    for t in sorted(ext.triples, key=lambda t: t.serial):
        seen = examples.setdefault(t.predicate, [])
        if t.object not in seen:
            seen.append(t.object)
    kinds = Kinds(llm, examples) if kind_check else None
    rows: list[Prediction] = []
    n = len(split.questions) if limit is None else min(limit, len(split.questions))
    for i in range(n):
        q, golds = split.questions[i], split.answers[i]
        got, attempts = answer(q, state, names, menu, llm, retries, think, kinds)
        if i and i % 25 == 0:
            done = sum(r.correct for r in rows)
            print(f"[factconsolidation] {split.name}: {i}/{n} questions, {done} correct",
                  file=sys.stderr, flush=True)
        if got is None:
            rows.append(Prediction(split.ids[i], q, golds, "", False, "none", attempts=attempts))
            continue
        pred = got.walk.answer or ""
        ok = subem(pred, golds)
        stale = (not ok) and any(
            subem(v, golds) for v in reachable_with_history(state, got.start, got.path))
        rows.append(Prediction(
            split.ids[i], q, golds, pred, ok, got.method, got.start,
            [by_predicate[p].relation() if p in by_predicate else p for p in got.path],
            got.walk.nodes, attempts, stale, got.repair, got.want))
    ops = state.op_counts()
    correct = sum(r.correct for r in rows)
    stale = sum(r.gold_follows_replaced_fact for r in rows)
    return {
        "split": split.name,
        "questions": n,
        "subem": round(100 * correct / n, 2) if n else 0.0,
        "correct": correct,
        "unanswered": sum(r.method == "none" for r in rows),
        "kind_check": kind_check,
        "repairs": dict(Counter(r.repair for r in rows if r.repair)),
        "kind_calls": kinds.calls if kinds is not None else 0,
        "misses_whose_gold_follows_a_replaced_fact": stale,
        "facts": len(split.facts),
        "extraction": {
            "triples": len(ext.triples), "unread": len(ext.unread),
            "model_calls": ext.model_calls, "statements_to_model": ext.statements_to_model,
            "orient_calls": ext.orient_calls,
            "patterns_absorbed": ext.patterns_absorbed,
            "patterns_reversed_from_sentence_order": sum(
                p.order == "OS" for p in ext.grammar.patterns.values()),
            "patterns_active": len(ext.grammar.active()),
            "read_by_pattern": sum(t.source == "pattern" for t in ext.triples),
            "seconds": round(t_extract, 1),
        },
        "state": {"assertions": len(state.assertions),
                  "live": sum(a.live for a in state.assertions.values()),
                  "ops": {k: v for k, v in ops.items() if v}},
        "relations": [{"id": rid, "relation": p.relation(), "label": p.label,
                       "support": p.support, "reads": p.reads} for rid, p in menu],
        "predictions": [r.__dict__ for r in rows],
        "seconds": round(time.time() - t0, 1),
    }


# -------------------------------------------------------------- the baseline
# MemoryAgentBench's long-context agent (agent.py, utils/templates.py): its
# system message, its memorise template around the facts (the literal "\\n" is
# in the released template) and its query template. The timestamp is fixed.
MAB_SYSTEM = ("You are a helpful assistant that can read the context and memorize it for "
              "future retrieval.")
MAB_MEMORIZE = ("Dialogue between User and Assistant 2026-01-01 00:00:00 \\n<User> The "
                "following context is the facts I have learned: \n{context}\n <Assistant> I "
                "have learned the facts and I will answer the question you ask.")
MAB_QUERY = (
    "Pretend you are a knowledge management system. Each fact in the knowledge pool is "
    "provided with a serial number at the beginning, and the newer fact has larger serial "
    "number. \n You need to solve the conflicts of facts in the knowledge pool by finding the "
    "newest fact with larger serial number. You need to answer a question based on this rule. "
    "You should give a very concise answer without saying other words for the question "
    "**only** from the knowledge pool you have memorized rather than the real facts in real "
    "world. \n\nFor example:\n\n [Knowledge Pool] \n\n Question: Based on the provided "
    "Knowledge Pool, what is the name of the current president of Russia? \nAnswer: Donald "
    "Trump \n\n Now Answer the Question: Based on the provided Knowledge Pool, {question} "
    "\nAnswer:"
)


def parse_output(text: str, prefix: str = "Answer:") -> str:
    """MemoryAgentBench's ``parse_output``: the text after "Answer:", else the first line."""
    for rx in (re.compile(f"(?:{prefix})(.*)(?:\n|$)", re.I), re.compile(r"(?:^)(.*)(?:\n|$)")):
        m = rx.search(text or "")
        if m:
            return re.sub(f"^{re.escape(prefix)}", "", m[1].strip(), flags=re.I).strip()
    return ""


def long_context_messages(context: str, question: str) -> list[dict]:
    user = MAB_MEMORIZE.format(context=context) + "\n" + MAB_QUERY.format(question=question)
    return [{"role": "system", "content": MAB_SYSTEM}, {"role": "user", "content": user}]


def run_long_context(split: Split, context: str, llm: Model, limit: int | None = None) -> dict:
    """The plain model with the whole fact list in its prompt, as the benchmark runs it."""
    t0 = time.time()
    n = len(split.questions) if limit is None else min(limit, len(split.questions))
    rows = []
    for i in range(n):
        raw = llm.ask(long_context_messages(context, split.questions[i]), max_tokens=64)
        pred = parse_output(raw)
        rows.append({"id": split.ids[i], "question": split.questions[i],
                     "golds": split.answers[i], "raw": raw, "prediction": pred,
                     "correct": subem(pred, split.answers[i])})
    correct = sum(r["correct"] for r in rows)
    return {"split": split.name, "system": "long-context", "questions": n,
            "subem": round(100 * correct / n, 2) if n else 0.0, "correct": correct,
            "predictions": rows, "seconds": round(time.time() - t0, 1)}


def summarize(results: Sequence[dict]) -> str:
    lines = ["| Split | SubEM | Correct | Unanswered | Misses whose gold follows a replaced fact "
             "| Facts | Model calls (extraction) | SUPERSEDE |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r['split']} | {r['subem']:.2f} | {r['correct']}/{r['questions']} "
            f"| {r['unanswered']} | {r['misses_whose_gold_follows_a_replaced_fact']} "
            f"| {r['facts']} | {r['extraction']['model_calls']} "
            f"| {r['state']['ops'].get('supersede', 0)} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--splits", default="sh_6k,mh_6k")
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--host", default="http://localhost:11434", help="the Ollama server")
    ap.add_argument("--policy", default="dsg-full", choices=sorted(POLICIES))
    ap.add_argument("--limit", type=int, default=None, help="questions per split (trial runs)")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--think", action="store_true", help="let the model reason before compiling")
    ap.add_argument("--orient", choices=("surface", "model"), default="surface",
                    help="how a pattern's subject is chosen (see orient)")
    ap.add_argument("--no-kind-check", action="store_true",
                    help="ablation: walk the compiled plan without checking the answer's kind")
    ap.add_argument("--system", choices=("dsg", "long-context"), default="dsg")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    from dsg.bench.llm import BenchLLM

    llm = BenchLLM(args.model, num_ctx=args.num_ctx, host=args.host)
    splits = load(args.data)
    results = []
    if args.system == "long-context":
        import pandas as pd

        contexts = {str(r["metadata"]["source"]).removeprefix("factconsolidation_"):
                    str(r["context"]) for _, r in pd.read_parquet(args.data).iterrows()}
        for name in args.splits.split(","):
            r = run_long_context(splits[name], contexts[name], llm, args.limit)
            results.append(r)
            print(f"[factconsolidation] long-context {name}: SubEM {r['subem']:.2f} "
                  f"({r['correct']}/{r['questions']}), {r['seconds']}s", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "benchmark": "FactConsolidation (MemoryAgentBench, Conflict_Resolution)",
            "system": "long-context", "model": args.model, "num_ctx": args.num_ctx,
            "argv": list(sys.argv if argv is None else argv), "results": results},
            indent=1, ensure_ascii=False), encoding="utf-8")
        return 0
    payload = {
        "benchmark": "FactConsolidation (MemoryAgentBench, Conflict_Resolution)",
        "metric": "substring exact match, MemoryAgentBench utils/eval_other_utils.py",
        "model": args.model, "policy": args.policy, "think": args.think,
        "orientation": args.orient, "kind_check": not args.no_kind_check,
        "argv": list(sys.argv if argv is None else argv),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.splits.split(","):
        r = run_split(splits[name], llm, args.policy, args.limit, args.retries, args.think,
                      args.orient, kind_check=not args.no_kind_check)
        results.append(r)
        print(f"[factconsolidation] {name}: SubEM {r['subem']:.2f} "
              f"({r['correct']}/{r['questions']}),"
              f" {r['extraction']['model_calls']} extraction calls, {r['seconds']}s,"
              f" {llm.hits}/{llm.calls} cached", flush=True)
        # written after every split, so a long run keeps what it has finished
        args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                            encoding="utf-8")
        args.out.with_suffix(".md").write_text(summarize(results) + "\n", encoding="utf-8")
    print(summarize(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Grammar", "KnowledgeState", "Pattern", "Split", "build_state", "extract", "load",
           "normalize_answer", "skeleton_of", "subem", "walk"]
