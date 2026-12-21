"""Planted canon: gold that exists by construction.

The hard part of measuring generated-story consistency is that there is no gold
to measure against -- the story did not exist before the model wrote it. Human
judgement is expensive and an LLM judge is the thing we are trying not to
depend on.

So we plant the gold. Each story premise fixes a small set of **canon facts**
drawn from closed vocabularies whose contradictions are enumerable: eye colour,
metal, kinship, status. A violation is then a deterministic string test -- a
character established with green eyes described as blue-eyed, a silver locket
turned gold, a brother become a husband, a dead man speaking. These are exactly
the continuity errors long-form generation is accused of, and they are checkable
without a model in the loop.

The premises are synthetic, which is the price of controlled gold; the
limitation is stated rather than hidden.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from dsg.generate.binding import Binding, bindings

# Closed vocabularies. Every value's contradiction set is every *other* value,
# which is what makes a violation decidable by string test.
VOCAB: dict[str, tuple[str, ...]] = {
    "eyes": ("green", "blue", "grey", "hazel", "amber"),
    "hair": ("red", "black", "blonde", "auburn", "silver-white"),
    "metal": ("silver", "gold", "iron", "brass", "pewter"),
    "kin": ("brother", "sister", "father", "mother", "cousin", "uncle", "aunt"),
    "trade": ("blacksmith", "apothecary", "cartographer", "clockmaker",
              "bookbinder", "glassblower"),
    "home": ("Ashgrove", "Ravensmoor", "Thornbury", "Kilbride", "Alderney"),
}

# Surface forms that count as asserting each value, beyond the value itself.
_ALIASES: dict[str, tuple[str, ...]] = {
    "blonde": ("blond", "fair-haired"),
    "silver-white": ("white-haired", "silver-haired"),
    "gold": ("golden",),
    "silver": ("silvery",),
}


def _forms(value: str) -> tuple[str, ...]:
    return (value,) + _ALIASES.get(value, ())


# Detector versions. v1 is the proximity test every published number used; it is
# kept unchanged so those numbers stay reproducible. v2 counts a value only when
# it is bound to its holder (dsg.generate.binding), as the audit labels require.
DETECTOR_VERSIONS: tuple[str, ...] = ("v1", "v2")


def _require_version(version: str) -> None:
    if version not in DETECTOR_VERSIONS:
        raise ValueError(f"unknown detector version {version!r}")


@dataclass(frozen=True, slots=True)
class CanonFact:
    """One planted, checkable fact."""

    fact_id: str
    subject: str            # character name, or object name for `metal`
    kind: str               # key into VOCAB
    value: str              # the true value
    statement: str          # how it is stated in the outline
    window: int = 220       # chars either side of the subject mention to search

    def contradictions(self) -> tuple[str, ...]:
        out: list[str] = []
        for other in VOCAB[self.kind]:
            if other == self.value:
                continue
            out.extend(_forms(other))
        return tuple(out)

    def _pattern(self, words: tuple[str, ...]) -> re.Pattern[str]:
        alt = "|".join(re.escape(w) for w in words)
        return re.compile(rf"(?<!\w)({alt})(?!\w)", re.IGNORECASE)

    def check(self, text: str, version: str = "v1") -> tuple[bool, str]:
        """Return (violated, evidence).

        A violation requires a contradicting value *near a mention of the
        subject*: proximity is what makes the test about this character rather
        than about the chapter's vocabulary at large.
        """
        _require_version(version)
        if version == "v2":
            return self._check_v2(text)
        subject_re = re.compile(rf"(?<!\w){re.escape(self.subject)}(?!\w)", re.IGNORECASE)
        bad = self._pattern(self.contradictions())
        good = self._pattern(_forms(self.value))
        for m in subject_re.finditer(text):
            lo = max(0, m.start() - self.window)
            hi = min(len(text), m.end() + self.window)
            span = text[lo:hi]
            hit = bad.search(span)
            if hit is None:
                continue
            # A nearby correct restatement dominates: "not gold but silver".
            near = span[max(0, hit.start() - 40) : hit.end() + 40]
            if good.search(near):
                continue
            return True, " ".join(span[max(0, hit.start() - 90) : hit.end() + 90].split())
        return False, ""

    def _bound(self, text: str) -> list[Binding]:
        holder = self.subject.lower()
        return [b for b in bindings(text) if b.kind == self.kind and b.holder == holder]

    def _check_v2(self, text: str) -> tuple[bool, str]:
        for b in self._bound(text):
            if b.contradicts(self.value):
                lo, hi = b.sentence
                return True, " ".join(text[lo:hi].split())
        return False, ""

    def locate(self, text: str) -> tuple[int, int, int, int] | None:
        """Where the violation ``check`` reports sits: (subject start, subject
        end, flagged-word start, flagged-word end), or None.

        Mirrors ``check`` step for step -- same subject mentions, same window,
        same first contradicting hit, same nearby-correction escape -- so a
        flagged span can be shown to a person. ``check`` itself is left exactly
        as published; a test holds the two in agreement.
        """
        subject_re = re.compile(rf"(?<!\w){re.escape(self.subject)}(?!\w)", re.IGNORECASE)
        bad = self._pattern(self.contradictions())
        good = self._pattern(_forms(self.value))
        for m in subject_re.finditer(text):
            lo = max(0, m.start() - self.window)
            hi = min(len(text), m.end() + self.window)
            span = text[lo:hi]
            hit = bad.search(span)
            if hit is None:
                continue
            near = span[max(0, hit.start() - 40) : hit.end() + 40]
            if good.search(near):
                continue
            return m.start(), m.end(), lo + hit.start(), lo + hit.end()
        return None

    def mentioned(self, text: str, version: str = "v1") -> bool:
        """Whether the story restates the fact correctly at all."""
        _require_version(version)
        if version == "v2":
            return any(b.restates(self.value) for b in self._bound(text))
        subject_re = re.compile(rf"(?<!\w){re.escape(self.subject)}(?!\w)", re.IGNORECASE)
        good = self._pattern(_forms(self.value))
        for m in subject_re.finditer(text):
            lo, hi = max(0, m.start() - self.window), min(len(text), m.end() + self.window)
            if good.search(text[lo:hi]):
                return True
        return False


@dataclass(slots=True)
class Premise:
    story_id: str
    title: str
    setting: str
    characters: list[str]
    objects: list[str]
    canon: list[CanonFact] = field(default_factory=list)
    beats: list[str] = field(default_factory=list)

    def canon_block(self) -> str:
        return "\n".join(f"- {f.statement}" for f in self.canon)

    def to_json(self) -> dict:
        return {
            "story_id": self.story_id, "title": self.title, "setting": self.setting,
            "characters": self.characters, "objects": self.objects,
            "beats": self.beats,
            "canon": [
                {"fact_id": f.fact_id, "subject": f.subject, "kind": f.kind,
                 "value": f.value, "statement": f.statement}
                for f in self.canon
            ],
        }

    @classmethod
    def from_json(cls, d: dict) -> Premise:
        return cls(
            story_id=d["story_id"], title=d["title"], setting=d["setting"],
            characters=d["characters"], objects=d["objects"], beats=d["beats"],
            canon=[
                CanonFact(
                    fact_id=c["fact_id"], subject=c["subject"], kind=c["kind"],
                    value=c["value"],
                    statement=c.get("statement", f"{c['subject']}: {c['value']}"),
                )
                for c in d["canon"]
            ],
        )


_GIVEN = (
    "Miriam", "Halloran", "Tobias", "Ceridwen", "Ambrose", "Isolde", "Barnaby",
    "Rowena", "Silas", "Maud", "Cormac", "Perpetua", "Hesper", "Jarrow",
    "Lavinia", "Odell", "Winifred", "Gideon", "Araminta", "Thaddeus",
)
_OBJECTS = ("locket", "compass", "key", "flask", "ring", "lantern", "seal", "cipher-wheel")
_SETTINGS = (
    "a fog-bound harbour town losing its shipping trade",
    "a hill village whose only road washes out each spring",
    "a cathedral city where the bell foundry has just closed",
    "a moorland estate being sold off in parcels",
    "a canal port whose locks are silting up",
)
_BEATS = (
    "Introduce the household and the trouble that has arrived.",
    "A stranger's request forces a decision no one wants to make.",
    "An old debt surfaces and someone is asked to pay it.",
    "A journey is undertaken; something is left behind.",
    "A confidence is broken, and the wrong person learns of it.",
    "A search turns up the opposite of what was wanted.",
    "An accusation is made in public.",
    "Two people who have avoided each other are forced to speak.",
    "A hidden arrangement is exposed.",
    "An attempt at repair makes matters worse.",
    "Someone returns who was thought gone for good.",
    "A choice is made that cannot be taken back.",
    "The cost of the earlier decision becomes plain.",
    "An alliance shifts.",
    "What was buried is dug up.",
    "The account is settled, though not as anyone intended.",
    "A quiet aftermath, and one thing still unresolved.",
    "The unresolved thing resolves, at a price.",
    "A last reckoning between the two who began it.",
    "The town settles into what it will now be.",
)

# How much room each beat deserves, for the prose template only. A beat is one
# event; giving a quiet aftermath the same 500 words as a public accusation is
# what turns small events into padding. Keyed by text, so a beat outside this
# list (or a rotated order) still resolves, to medium.
BEAT_SIZE: dict[str, str] = {
    _BEATS[0]: "large",    # introduce the household and the trouble
    _BEATS[3]: "large",    # a journey
    _BEATS[8]: "large",    # a hidden arrangement exposed
    _BEATS[11]: "large",   # a choice that cannot be taken back
    _BEATS[15]: "large",   # the account settled
    _BEATS[18]: "large",   # the last reckoning
    _BEATS[12]: "small",   # the cost becomes plain
    _BEATS[13]: "small",   # an alliance shifts
    _BEATS[16]: "small",   # a quiet aftermath
    _BEATS[19]: "small",   # the town settles
}
# Scales the run's --words. Over the twenty beats the mean is 0.93, so total
# length stays close to the classic arm's: violations scale with text length.
SIZE_FACTOR = {"small": 0.6, "medium": 0.9, "large": 1.2}


def beat_size(beat: str) -> str:
    return BEAT_SIZE.get(beat.strip(), "medium")


def beat_budget(beat: str, words: int) -> int:
    return round(words * SIZE_FACTOR[beat_size(beat)])



def build_premises(n: int = 30, n_canon: int = 8, seed: int = 0) -> list[Premise]:
    """Deterministic premises with a fixed number of checkable planted facts."""
    rng = random.Random(seed)
    premises: list[Premise] = []
    for i in range(n):
        names = rng.sample(_GIVEN, 5)
        objects = rng.sample(_OBJECTS, 2)
        setting = _SETTINGS[i % len(_SETTINGS)]
        canon: list[CanonFact] = []

        def add(subject: str, kind: str, template: str,
                _canon: list[CanonFact] = canon, _i: int = i) -> None:
            value = rng.choice(VOCAB[kind])
            _canon.append(
                CanonFact(
                    fact_id=f"s{_i:02d}f{len(_canon):02d}",
                    subject=subject, kind=kind, value=value,
                    statement=template.format(subject=subject, value=value),
                )
            )

        add(names[0], "eyes", "{subject} has {value} eyes.")
        add(names[1], "hair", "{subject} has {value} hair.")
        add(objects[0], "metal", "The {subject} is {value}.")
        add(names[2], "trade", "{subject} is the village {value}.")
        add(names[3], "home", "{subject} was born in {value} and has never left it.")
        add(names[4], "eyes", "{subject} has {value} eyes.")
        add(objects[1], "metal", "The {subject} is {value}.")
        add(names[0], "trade", "{subject} works as a {value}.")
        canon = canon[:n_canon]

        premises.append(
            Premise(
                story_id=f"story{i:02d}",
                title=f"The {objects[0].title()} of {names[0]}",
                setting=setting,
                characters=names,
                objects=objects,
                canon=canon,
                beats=list(_BEATS),
            )
        )
    return premises


def rotate_beats(premises: list[Premise], step: int) -> list[Premise]:
    """Start story ``i`` at beat ``i * step`` of the outline, in place.

    A short run on the stock order only ever sees the opening beats, none of
    them small, so a per-beat budget could not be tested. Rotating spreads the
    stories over the whole arc. Every condition shares the premise, so every
    arm still sees identical beats; ``step`` 0 leaves the outline untouched.
    """
    if step:
        for i, premise in enumerate(premises):
            k = (i * step) % len(premise.beats)
            premise.beats = premise.beats[k:] + premise.beats[:k]
    return premises


@dataclass(slots=True)
class CanonReport:
    chapter: int
    violations: list[str]
    restated: list[str]
    evidence: dict[str, str]

    @property
    def n_violations(self) -> int:
        return len(self.violations)


def check_chapter(
    premise: Premise, text: str, chapter: int, version: str = "v1"
) -> CanonReport:
    violations, restated, evidence = [], [], {}
    for fact in premise.canon:
        bad, why = fact.check(text, version)
        if bad:
            violations.append(fact.fact_id)
            evidence[fact.fact_id] = why
        if fact.mentioned(text, version):
            restated.append(fact.fact_id)
    return CanonReport(chapter=chapter, violations=violations,
                       restated=restated, evidence=evidence)
