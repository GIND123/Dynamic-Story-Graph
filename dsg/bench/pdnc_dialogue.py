"""PDNC quote attribution through a dialogue graph.

PDNC (Vishnubhotla et al. 2022) annotates the speakers of 35,978 quotations in
28 novels. Published systems read a window on both sides of each quote, where
the speech tag usually sits ('..." said Elizabeth'). Half the scored quotes have
no tag at all, and for those a reader relies on how conversation works. This
module encodes that knowledge as a dialogue graph over a novel's quotes in
reading order:

- a named speech tag anchors a quote to a character;
- a he/she tag constrains the speaker's gender, and an "I" tag points at the
  narrator, whose identity is learned from the book as it is read;
- inside one paragraph the speaker usually goes on;
- in a back-and-forth the turn before last speaks again;
- a name in vocative position names the next speaker, and is not the speaker
  of its own turn;
- narration just before a quote that names one character points at them.

The graph is a second-order hidden Markov model over speakers: the state at
quote k is (speaker of k-1, speaker of k). Two readings:

- ``causal``: forward filtering under the E1 rule -- at quote k the model may use
  text before the quote and the quote's own words, never the narration after it.
  Once quote k is predicted its trailing tag is read and folded into the
  history, so the belief about who said it is *revised* before quote k+1. This
  is DSG's revision step at the granularity of a dialogue turn.
- ``full``: forward-backward smoothing over the whole book, the view every
  published system has.

An optional language-model reading adds one emission per quote (its choice from
the cast, weighted by a reliability), so the graph arbitrates between the model
and the structure of the conversation (see ``--votes``).

Scoring follows Michel et al. (2024): the 22 first-release novels, quotes whose
speaker utters at least ten, accuracy averaged over novels. Micro accuracy and
the explicit / anaphoric / implicit split are reported too. Gold quote spans and
the gold cast with aliases are inputs, as in every published PDNC system.

    python -m dsg.bench.pdnc_dialogue --mode full
    python -m dsg.bench.pdnc_dialogue --mode causal
"""

from __future__ import annotations

import argparse
import ast
import bisect
import csv
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path("data/bench/project-dialogism-novel-corpus/data")
INDEX = Path("data/bench/project-dialogism-novel-corpus/PDNC-Novel-Index.csv")
OUT = Path("audit/bench/pdnc_dialogue.json")
# Added in PDNC's June 2023 release; Michel et al. (2024) Table 1 excludes them.
SECOND_RELEASE = frozenset({"APassageToIndia", "MansfieldPark", "WinnieThePooh",
                            "WhereAngelsFearToTread", "OliverTwist", "HardTimes"})
MIN_QUOTES = 10
KINDS = ("Explicit", "Anaphoric", "Implicit")

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


# ---------------------------------------------------------------- data


@dataclass(frozen=True, slots=True)
class Character:
    name: str
    aliases: frozenset[str]
    gender: str


@dataclass(frozen=True, slots=True)
class Quote:
    id: str
    spans: tuple[tuple[int, int], ...]
    speaker: str
    kind: str

    @property
    def start(self) -> int:
        return self.spans[0][0]

    @property
    def end(self) -> int:
        return self.spans[-1][1]


@dataclass(slots=True)
class Book:
    name: str
    text: str
    cast: tuple[Character, ...]
    quotes: tuple[Quote, ...]
    person: str = "third"
    narrator_gender: str = ""

    def gold(self, quote: Quote) -> frozenset[int]:
        """Cast indices whose aliases contain the annotated speaker string.

        Names are compared after E1's ``normalise_name``, so a prediction counts
        exactly when E1's scorer would count it.
        """
        from dsg.eval.attribution import normalise_name

        key = normalise_name(quote.speaker)
        return frozenset(i for i, c in enumerate(self.cast)
                         if key in {normalise_name(a) for a in c.aliases})

    def scored(self) -> list[bool]:
        """The published item set: speakers who utter at least MIN_QUOTES quotes."""
        counts = Counter(q.speaker for q in self.quotes)
        return [counts[q.speaker] >= MIN_QUOTES for q in self.quotes]


def _literal(raw: str, default):
    try:
        return ast.literal_eval((raw or "").strip() or repr(default))
    except (ValueError, SyntaxError):
        return default


def _index(path: Path = INDEX) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            person = {"1.0": "first", "3.0": "third"}.get(row.get("Narrative Person", ""), "third")
            gender = (row.get("Narrator Gender (M/F/A/U)") or "").strip()
            out[row["Folder Name"].strip()] = {"person": person, "narrator_gender": gender}
    return out


def load_book(folder: Path, index: dict[str, dict[str, str]] | None = None) -> Book:
    text = (folder / "novel_text.txt").read_text(encoding="utf-8")
    cast = []
    with (folder / "character_info.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("Main Name") or "").strip()
            if not name:
                continue
            raw = _literal(row.get("Aliases", ""), [])
            raw = raw if isinstance(raw, set | list | tuple) else [raw]
            aliases = {str(a).strip() for a in raw}
            aliases = frozenset(a for a in aliases | {name} if a)
            cast.append(Character(name, aliases, (row.get("Gender") or "").strip()))
    quotes = []
    with (folder / "quotation_info.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            spans = tuple((int(a), int(b)) for a, b in _literal(row.get("quoteByteSpans", ""), []))
            if spans:
                quotes.append(Quote(row["quoteID"].strip(), tuple(sorted(spans)),
                                    (row.get("speaker") or "").strip(),
                                    (row.get("quoteType") or "").strip()))
    quotes.sort(key=lambda q: q.start)
    meta = (index or {}).get(folder.name, {})
    return Book(folder.name, text, tuple(cast), tuple(quotes),
                meta.get("person", "third"), meta.get("narrator_gender", ""))


def speaking_cast(book: Book) -> Book:
    """The book with its cast cut to the characters who speak at least one quote.

    PDNC's character lists also hold characters who never speak, among them
    unresolved descriptions such as "The Lad" beside "Dorian Gray". The
    published whole-text protocol (Michel et al., 2024) offers the model only
    the speaking characters, so a comparison with it reads with this cast.
    """
    from dsg.eval.attribution import normalise_name

    spoken = {normalise_name(q.speaker) for q in book.quotes}
    keep = tuple(c for c in book.cast if {normalise_name(a) for a in c.aliases} & spoken)
    return Book(book.name, book.text, keep, book.quotes, book.person, book.narrator_gender)


def with_cast(book: Book, cast: str) -> Book:
    """``cast``: "full" (PDNC's character list) or "speaking" (``speaking_cast``)."""
    if cast == "full":
        return book
    if cast == "speaking":
        return speaking_cast(book)
    raise ValueError(f"unknown cast {cast!r}")


def published(root: Path = ROOT) -> list[str]:
    return sorted(p.name for p in root.iterdir()
                  if (p / "novel_text.txt").exists() and p.name not in SECOND_RELEASE)


# ---------------------------------------------------------------- names


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


TITLES = _words("""mr mrs miss ms dr sir lady lord st captain colonel mme madame monsieur m
mlle mademoiselle aunt uncle cousin mister master mistress professor the a an of old young little
poor dear my his her doctor father mother sister brother general major admiral rev reverend count
countess prince princess king queen duke duchess baron baroness de la le van von der""")
DETERMINERS = _words("the a an his her my our their old young little poor")
SPEECH_VERBS = _words("""said says say cried replied answered asked returned exclaimed
continued added observed remarked rejoined whispered muttered murmured shouted called began
interrupted resumed repeated inquired enquired demanded declared explained pursued persisted urged
protested retorted groaned sighed laughed sobbed faltered stammered gasped screamed roared growled
snapped sneered responded concluded admitted agreed assented suggested ventured insisted maintained
thought read wrote went broke put chimed burst ejaculated echoed objected pleaded moaned breathed
hissed yelled bellowed shrieked panted grumbled grunted corrected commented announced proceeded
reasoned argued warned promised confessed confided complained lamented boasted remonstrated
expostulated interposed queried mused cries asks replies answers returns exclaims continues adds
observes remarks whispers mutters murmurs shouts calls begins repeats says thinks""")
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_ABBREV = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|Mme|Mlle|M|Messrs|Rev|Col|Capt|Gen|Lt|Sgt)\.")
_PRONOUN = {"he": "M", "she": "F", "I": "I"}
# Nouns that name a speaker without naming them ("cried his wife").
_FEMALE = _words("""wife lady woman girl mother sister aunt daughter niece widow mistress
maid queen princess duchess countess madam madame miss mrs hostess heroine bride""")
_MALE = _words("""husband man gentleman boy father brother uncle son nephew widower master
king prince duke count lord sir mr host fellow lad youth""")


def _key(words: Sequence[str]) -> str:
    return " ".join(w[:-2] if w.endswith("'s") else w for w in words)


@dataclass(frozen=True, slots=True)
class Mention:
    start: int
    end: int
    who: frozenset[int]
    in_quote: bool


class Names:
    """Every place a character is named, found once per book.

    Aliases are matched as written with periods dropped ("Mr. Bennet" and "Mr
    Bennet" alike). Single words match case-sensitively, so "Will" the name is
    not "will" the verb; multi-word forms also match in lower case ("the old
    lady"). A capitalised word that occurs inside exactly one character's
    aliases ("Rodney" in "William Rodney") names that character too.
    """

    def __init__(self, cast: Sequence[Character]) -> None:
        exact: dict[str, set[int]] = {}
        lower: dict[str, set[int]] = {}
        for i, c in enumerate(cast):
            for alias in c.aliases:
                words = _WORD.findall(alias)
                if not words:
                    continue
                exact.setdefault(_key(words), set()).add(i)
                if len(words) > 1:
                    lower.setdefault(_key(words).lower(), set()).add(i)
        tokens: dict[str, set[int]] = {}
        for i, c in enumerate(cast):
            for alias in c.aliases:
                for w in _WORD.findall(alias):
                    if w[0].isupper() and w.lower() not in TITLES and len(w) > 1:
                        tokens.setdefault(w, set()).add(i)
        for w, ids in tokens.items():
            exact.setdefault(w, ids)
        self.exact = {k: frozenset(v) for k, v in exact.items()}
        self.lower = {k: frozenset(v) for k, v in lower.items()}
        self.longest = max((len(k.split()) for k in self.exact), default=1)

    def scan(self, text: str, offset: int = 0) -> list[tuple[int, int, frozenset[int]]]:
        """Leftmost-longest name matches in ``text``, as absolute offsets."""
        words = [(m.start(), m.end(), m.group()) for m in _WORD.finditer(text)]
        out = []
        i = 0
        while i < len(words):
            hit = None
            for n in range(min(self.longest, len(words) - i), 0, -1):
                chunk = [w for _s, _e, w in words[i:i + n]]
                key = _key(chunk)
                who = self.exact.get(key) or (self.lower.get(key.lower()) if n > 1 else None)
                if who:
                    hit = (n, who)
                    break
            if hit:
                n, who = hit
                out.append((offset + words[i][0], offset + words[i + n - 1][1], who))
                i += n
            else:
                i += 1
        return out

    def first(self, clause: str) -> tuple[str, object] | None:
        """The first name or he/she/I in a clause, by position."""
        names = self.scan(clause)
        pron = None
        for m in _WORD.finditer(clause):
            w = m.group()
            if w == "I" or w.lower() in ("he", "she"):
                pron = (m.start(), _PRONOUN.get(w, _PRONOUN.get(w.lower())))
                break
        if names and (pron is None or names[0][0] <= pron[0]):
            return ("name", names[0][2])
        if pron is not None:
            return ("pron", pron[1])
        for m in _WORD.finditer(clause):
            w = m.group().lower()
            if w in _FEMALE or w in _MALE:
                return ("pron", "F" if w in _FEMALE else "M")
        return None


def book_mentions(book: Book, names: Names) -> list[Mention]:
    """All name mentions in the book, marked as narration or speech."""
    spans = sorted(s for q in book.quotes for s in q.spans)
    starts = [s for s, _e in spans]
    out = []
    for s, e, who in names.scan(book.text):
        j = bisect.bisect_right(starts, s) - 1
        inside = j >= 0 and spans[j][0] <= s < spans[j][1]
        out.append(Mention(s, e, who, inside))
    return out


# ---------------------------------------------------------------- gender

# Titles that fix a character's gender when an alias carries them ("Mrs. Long").
_MALE_TITLES = _words("""mr sir lord duke king prince count baron father uncle brother master
monsieur m earl marquis rev reverend mister signor herr squire viscount emperor""")
_FEMALE_TITLES = _words("""mrs miss ms lady duchess queen princess countess baroness mother aunt
sister madame mme mlle mademoiselle dame mistress signora frau marchioness empress""")
_HE = frozenset({"he", "him", "his", "himself"})
_THIRD = re.compile(r"\b(he|him|his|himself|she|her|hers|herself)\b", re.I)
_QUOTE_MARK = re.compile(r"[\"\u201c\u201d]")


def infer_genders(book: Book, mentions: Sequence[Mention]) -> tuple[str, ...]:
    """Each character's gender as the text shows it: "M", "F" or "U" (unknown).

    A gendered title in an alias decides ("Mrs. Long", "Sir Walter"); else the
    first third-person pronoun after the character is named in narration,
    within the paragraph and before anyone else is named, votes, and a 70%
    majority of at least two votes decides. PDNC's gold genders are not read,
    so the graph needs only what published systems get: spans and the cast.
    """
    titles = [[0, 0] for _ in book.cast]
    for i, c in enumerate(book.cast):
        for alias in c.aliases:
            for w in _WORD.findall(alias):
                if w[0].isupper() and w.lower().rstrip(".") in _MALE_TITLES:
                    titles[i][0] += 1
                if w[0].isupper() and w.lower().rstrip(".") in _FEMALE_TITLES:
                    titles[i][1] += 1
    votes = [[0, 0] for _ in book.cast]
    text = book.text
    for k, m in enumerate(mentions):
        if m.in_quote or len(m.who) != 1:
            continue
        end = mentions[k + 1].start if k + 1 < len(mentions) else len(text)
        window = text[m.end:min(end, m.end + 200)].split("\n\n", 1)[0]
        cut = _QUOTE_MARK.search(window)
        hit = _THIRD.search(window[:cut.start()] if cut else window)
        if hit:
            votes[next(iter(m.who))][0 if hit.group(1).lower() in _HE else 1] += 1
    out = []
    for (tm, tf), (vm, vf) in zip(titles, votes, strict=True):
        if tm != tf:
            out.append("M" if tm > tf else "F")
        elif vm + vf >= 2 and max(vm, vf) >= 0.7 * (vm + vf):
            out.append("M" if vm > vf else "F")
        else:
            out.append("U")
    return tuple(out)


def infer_person(book: Book) -> str:
    """"first" when the narration says "I" at least ten times per thousand words.

    PDNC's four first-person narrators (Hastings, Watson, Jake Barnes, the
    gambler) use it 22-32 times per thousand words; no third-person novel
    reaches 5, letters and frame narrators included.
    """
    spans = sorted(s for q in book.quotes for s in q.spans)
    parts, last = [], 0
    for a, b in spans:
        parts.append(book.text[last:a])
        last = max(last, b)
    parts.append(book.text[last:])
    narration = " ".join(parts)
    words = len(_WORD.findall(narration)) or 1
    return "first" if 1000 * len(re.findall(r"\bI\b", narration)) / words >= 10 else "third"


# ---------------------------------------------------------------- tags and evidence


@dataclass(frozen=True, slots=True)
class Tag:
    kind: str  # "name" or "pron"
    value: object  # frozenset of cast indices, or "M" / "F" / "I"


def _protect(s: str) -> str:
    return _ABBREV.sub(lambda m: m.group(1) + "\u2024", s)


_ING = _words("""saying crying replying answering asking adding exclaiming continuing observing
remarking whispering muttering murmuring shouting calling beginning interrupting repeating inquiring
enquiring demanding declaring explaining protesting retorting sighing laughing sobbing stammering
gasping screaming exclaiming responding concluding insisting suggesting""")
_MORE = _words("""mourned wailed cooed purred drawled lisped chuckled giggled sniffed snorted
scolded soothed teased taunted coaxed implored entreated begged demanded commanded ordered
replied rejoined retorted resumed recommenced interjected volunteered stated added""")
_VERBS = SPEECH_VERBS | _ING | _MORE


def clause_after(region: str) -> str:
    """The clause right after a quote, up to the first comma or stop.

    Skips the quote's own closing marks first, so '!" said Hall' reads as
    "said Hall". Cutting at the first comma keeps "cried Lord Henry" out of
    "cried Lord Henry, dipping his white fingers into a bowl".
    """
    t = _protect(region)
    lead = re.match(r"[\s,\"'\u201d\u2019!?\-\u2014]*", t)
    rest = t[lead.end():]
    m = re.match(r"([^,.;:!?\"\u201c\u2014]{0,80})", rest)
    return (m.group(1) if m else "").replace("\u2024", ".")


def clause_before(region: str) -> tuple[str, str]:
    """The narration just before a quote, and how it ends (':' ',' '.' or '').

    ``region`` ends where the quote's opening mark would be. The clause is the
    text since the previous sentence break; a clause that directly follows
    another quote's closing mark is that quote's tag, not this one's, and is
    refused.
    """
    t = _protect(region).rstrip()
    if not t or t[-1] not in ":,.":
        return "", ""
    end = t[-1]
    m = re.search(r"([^.;!?\"\u201d]{0,120})$", t[:-1])
    if not m:
        return "", ""
    before = t[:m.start()].rstrip()
    if before.endswith(("\"", "\u201d")) and end != ":":
        return "", ""
    return m.group(1).replace("\u2024", "."), end


def _mentions(clause: str, names: Names) -> list[tuple[int, str, object]]:
    """Names and he/she/I in a clause, by position."""
    out = [(s, "name", who) for s, _e, who in names.scan(clause)]
    for m in _WORD.finditer(clause):
        w = m.group()
        if w == "I" or w.lower() in ("he", "she"):
            out.append((m.start(), "pron", _PRONOUN.get(w, _PRONOUN.get(w.lower()))))
        elif w.lower() in _FEMALE or w.lower() in _MALE:
            out.append((m.start(), "noun", "F" if w.lower() in _FEMALE else "M"))
    return sorted(out, key=lambda x: x[0])


def _as_tag(hit) -> Tag | None:
    if hit is None:
        return None
    _pos, kind, value = hit
    return Tag("name" if kind == "name" else "pron", value)


def tag_in(clause: str, names: Names) -> Tag | None:
    """A trailing tag: a short clause with a speech verb; its first mention speaks."""
    words = [w.lower() for w in _WORD.findall(clause)]
    if not words or len(words) > 8 or not set(words) & _VERBS:
        return None
    found = _mentions(clause, names)
    names_first = [f for f in found if f[1] != "noun"] or found
    return _as_tag(names_first[0]) if names_first else None


def lead_tag(clause: str, end: str, names: Names) -> Tag | None:
    """A leading tag ("Poirot smiled and answered:", "Mr Todd said,", "Dolly interrupted him.").

    The speaker is the mention nearest before the last speech verb, else the
    nearest after it. A clause ending in a colon introduces speech even without
    a speech verb ("Heavywether fell upon him:"), and then its first name speaks.
    """
    words = list(_WORD.finditer(clause))
    if not words or len(words) > 16:
        return None
    verbs = [m.start() for m in words if m.group().lower() in _VERBS]
    if end == "." and (not verbs or len(words) > 6):
        return None
    if end == "," and not verbs:
        return None
    found = [f for f in _mentions(clause, names) if f[1] != "noun"]
    if not found:
        return None
    if verbs:
        v = verbs[-1]
        before = [f for f in found if f[0] < v]
        after = [f for f in found if f[0] > v]
        return _as_tag(before[-1] if before else (after[0] if after else None))
    return _as_tag(found[0])


@dataclass(slots=True)
class Evidence:
    """What bears on one quote's speaker, split by when a reader has it."""

    link: str  # "start", "same" (same paragraph), "turn" (next paragraph), "loose"
    pre: Tag | None = None  # a leading tag, read before the quote
    post: Tag | None = None  # a trailing or interrupting tag, read after it
    beat: frozenset[int] = frozenset()  # named in narration just before the quote
    vocative: frozenset[int] = frozenset()  # addressed by name inside the quote
    named: frozenset[int] = frozenset()  # named elsewhere inside the quote


GAP = 160  # characters of narration within which two quotes are one exchange


def evidence(book: Book, names: Names, mentions: list[Mention]) -> list[Evidence]:
    text, quotes = book.text, book.quotes
    starts = [m.start for m in mentions]
    out = []
    for k, q in enumerate(quotes):
        if k == 0:
            link = "start"
        else:
            between = text[quotes[k - 1].end:q.start]
            if len(between) > GAP or "chapter" in between.lower():
                link = "loose"
            else:
                link = "same" if "\n\n" not in between else "turn"
        ev = Evidence(link)
        # trailing and interrupting tags
        nxt = quotes[k + 1].start if k + 1 < len(quotes) else len(text)
        regions = [text[e:s2] for (_a, e), (s2, _b) in zip(q.spans, q.spans[1:], strict=False)]
        tail = text[q.end:min(nxt, q.end + 240)]
        regions.append(tail.split("\n\n")[0])
        for r in regions:
            ev.post = tag_in(clause_after(r), names)
            if ev.post:
                break
        # leading tag: the end of this paragraph's narration, or the last line of
        # the previous paragraph when it ends with a colon
        lo = max(quotes[k - 1].end if k else 0, q.start - 240)
        raw = text[lo:q.start]
        body = raw.rstrip().rstrip("\"'\u201c\u2018").rstrip()
        opens_paragraph = "\n\n" in raw[len(body):]
        body = body.split("\n\n")[-1]
        clause, end = clause_before(body)
        if clause and (end == ":" or not opens_paragraph):
            ev.pre = lead_tag(clause, end, names)
        # narration beat: the only character named between paragraph start and quote
        para = text.rfind("\n\n", 0, q.start)
        lo = max(para + 2 if para != -1 else 0, quotes[k - 1].end if k else 0)
        i = bisect.bisect_left(starts, lo)
        beat = set()
        while i < len(mentions) and mentions[i].start < q.start:
            if not mentions[i].in_quote and len(mentions[i].who) == 1:
                beat |= mentions[i].who
            i += 1
        if len(beat) == 1:
            ev.beat = frozenset(beat)
        # names inside the quote's own words
        voc, named = set(), set()
        for a, b in q.spans:
            i = bisect.bisect_left(starts, a)
            while i < len(mentions) and mentions[i].start < b:
                m = mentions[i]
                left = text[a:m.start].rstrip()
                right = text[m.end:b].lstrip()
                opener = (not left or left.endswith((",", "!", "?"))
                          or left.lower().endswith(("dear", "oh", "o")))
                closer = not right or right[0] in ",.!?;"
                (voc if opener and closer else named).update(m.who)
                i += 1
        ev.vocative = frozenset(voc)
        ev.named = frozenset(named - voc)
        out.append(ev)
    return out


# ---------------------------------------------------------------- the graph


@dataclass(frozen=True, slots=True)
class Params:
    same: float = 0.85  # same paragraph: the speaker goes on
    alt: float = 0.80  # next paragraph of an exchange: the turn before last speaks
    cont: float = 0.06  # next paragraph of an exchange: the last speaker goes on
    loose: float = 0.25  # after a narration gap: the last speaker goes on
    anchor: float = 1000.0  # a named tag (about 99% reliable)
    pron: float = 25.0  # a he/she tag agrees in gender
    narrator: float = 25.0  # an "I" tag and the learned narrator
    beat: float = 4.0  # the one character named just before the quote
    voc_next: float = 4.0  # addressed in the previous turn
    voc_self: float = 0.15  # addressed in the quote itself
    named_self: float = 0.6  # named in the third person in the quote itself
    recent: float = 3.0  # salience of narration mentions
    spoke: float = 2.0  # salience of recent speech
    window: int = 2500  # salience window, characters
    vote: float = 8.0  # likelihood ratio of a language-model choice
    present: float = 0.5  # salience mass of a first-person narrator
    voc_partner: float = 4.0  # the quote's vocative names the interlocutor
    voice: float = 0.0  # weight of the per-book voice model (0 = off)
    voice_min: int = 5  # anchored quotes a character needs before their voice counts


# Tuned on the six second-release novels (the dev set) with the E1 votes, by
# coordinate search; the 22 published novels were not used.
PRESETS = {
    "full": Params(same=0.8, alt=0.8, cont=0.02, loose=0.25, anchor=10000.0, pron=150.0,
                   narrator=5.0, beat=8.0, voc_next=8.0, voc_self=0.02, voc_partner=4.0),
    "causal": Params(same=0.9, alt=0.7, cont=0.02, loose=0.25, anchor=100.0, pron=150.0,
                     narrator=25.0, beat=8.0, voc_next=8.0, voc_self=0.05, voc_partner=8.0),
}


class Reader:
    """Reads a book quote by quote, keeping the dialogue state."""

    def __init__(self, book: Book, params: Params | None = None, metadata: str = "text") -> None:
        """``metadata``: "text" infers genders, narrative person and (not) the
        narrator's gender from the novel; "gold" reads PDNC's annotations."""
        self.book, self.p = book, params or Params()
        self.names = Names(book.cast)
        self.mentions = book_mentions(book, self.names)
        self.starts = [m.start for m in self.mentions]
        self.ev = evidence(book, self.names, self.mentions)
        self.n = len(book.cast)
        if metadata == "text":
            self.gender = np.array(infer_genders(book, self.mentions))
            self.person, self.narrator_gender = infer_person(book), ""
        elif metadata == "gold":
            self.gender = np.array([c.gender for c in book.cast])
            self.person, self.narrator_gender = book.person, book.narrator_gender
        else:
            raise ValueError(f"unknown metadata source {metadata!r}")
        # P(a he/she tag | speaker): a known gender agrees or not; an unknown
        # one agrees half the time
        self._agree = {g: np.where(self.gender == g, self.p.pron,
                                   np.where(self.gender == "U", (self.p.pron + 1) / 2, 1.0))
                       for g in ("M", "F")}
        # how often each character is named in narration and inside speech: a
        # first-person narrator is named by others but rarely by the narration
        self.in_narration = np.zeros(self.n)
        self.in_speech = np.zeros(self.n)
        self.words = [Counter(w.lower() for a, b in q.spans
                              for w in _WORD.findall(book.text[a:b])) for q in book.quotes]

    def _anchor(self, k: int) -> int | None:
        """The one character quote k's own tags name, if any."""
        for tag in (self.ev[k].post, self.ev[k].pre):
            if tag is not None and tag.kind == "name" and len(tag.value) == 1:
                return next(iter(tag.value))
        return None

    def _voice(self, k: int, voices: dict[int, Counter], background: Counter) -> np.ndarray:
        """How much more likely each character is to have said quote k's words.

        A multinomial model per character, trained on quotes their tags name --
        the "fictional voice" signal of Michel et al. (2024) -- against the book's
        background, damped by sqrt(length) and by the weight ``voice``.
        """
        f = np.ones(self.n)
        words = self.words[k]
        if self.p.voice <= 0 or not words:
            return f
        bg_total = sum(background.values()) + 1
        vocab = len(background) + 1
        size = sum(words.values())
        scores = {}
        for c, counts in voices.items():
            total = sum(counts.values())
            if counts["__quotes__"] < self.p.voice_min:
                continue
            llr = 0.0
            for w, n in words.items():
                pc = (counts[w] + 0.5) / (total + 0.5 * vocab)
                pb = (background[w] + 0.5) / (bg_total + 0.5 * vocab)
                llr += n * np.log(pc / pb)
            scores[c] = llr / np.sqrt(size)
        if scores:
            top = max(scores.values())
            for c, v in scores.items():
                f[c] = np.exp(self.p.voice * (v - top))
            floor = min(f[c] for c in scores)
            for c in range(self.n):
                if c not in scores:
                    f[c] = floor
        return f

    def _salience(self, k: int, spoke: list[tuple[int, np.ndarray]]) -> np.ndarray:
        p, start = self.p, self.book.quotes[k].start
        w = np.full(self.n, 0.02)
        lo = max(0, start - p.window)
        i = bisect.bisect_left(self.starts, lo)
        while i < len(self.mentions) and self.mentions[i].start < start:
            m = self.mentions[i]
            if not m.in_quote and len(m.who) == 1:
                w[next(iter(m.who))] += p.recent * (0.5 + (m.start - lo) / p.window)
            i += 1
        for j, dist in spoke[-6:]:
            w += p.spoke * dist * 0.7 ** (k - j)
        return w / w.sum()

    def _count_names(self, upto: int, done: int) -> int:
        """Advance the narration/speech name counts to offset ``upto``."""
        while done < len(self.mentions) and self.mentions[done].start < upto:
            m = self.mentions[done]
            if len(m.who) == 1:
                c = next(iter(m.who))
                (self.in_speech if m.in_quote else self.in_narration)[c] += 1
            done += 1
        return done

    def _narrator(self, i_mass: np.ndarray) -> np.ndarray:
        """Belief about who "I" is: learned I-tag mass, then the naming asymmetry."""
        if self.person != "first":
            return np.ones(self.n)
        prior = (self.in_speech + 1.0) / (self.in_narration + 1.0)
        if self.narrator_gender in ("M", "F"):
            prior = prior * np.where(self.gender == self.narrator_gender, 1.0,
                                     np.where(self.gender == "U", 0.55, 0.1))
        belief = prior / prior.sum() + 2.0 * i_mass / max(i_mass.sum(), 1.0)
        return belief / belief.max()

    def _tag_factor(self, tag: Tag | None, narrator: np.ndarray) -> np.ndarray:
        p, e = self.p, np.ones(self.n)
        if tag is None:
            return e
        if tag.kind == "name":
            for c in tag.value:
                e[c] *= p.anchor / len(tag.value)
        elif tag.value in ("M", "F"):
            e *= self._agree[tag.value]
        elif tag.value == "I":
            e *= 1.0 + (p.narrator - 1.0) * narrator
        return e

    def _pre_factor(self, k: int, narrator: np.ndarray) -> np.ndarray:
        p, ev = self.p, self.ev[k]
        e = self._tag_factor(ev.pre, narrator)
        for c in ev.beat:
            e[c] *= p.beat
        for c in ev.vocative:
            e[c] *= p.voc_self
        for c in ev.named:
            e[c] *= p.named_self
        if k and ev.link == "turn":
            for c in self.ev[k - 1].vocative:
                e[c] *= p.voc_next
        return e

    def _step(self, alpha: np.ndarray, link: str, prior: np.ndarray, e: np.ndarray) -> np.ndarray:
        """One quote forward. alpha[s, o]: s is the speaker, o the interlocutor.

        A new paragraph of an exchange hands the floor to the interlocutor
        (s, o) -> (o, s); the speaker may go on, (s, o) -> (s, o); or someone
        new speaks, (s, o) -> (c, s).
        """
        p = self.p
        m = alpha.sum(axis=1)  # P(speaker = s)
        newcomer = np.outer(prior, m)  # [c, s]
        np.fill_diagonal(newcomer, 0.0)
        if link == "turn":
            new = alpha.T * p.alt + alpha * p.cont + newcomer * (1 - p.alt - p.cont)
        else:
            stay = p.same if link == "same" else p.loose
            new = alpha * stay + newcomer * (1 - stay)
        new = new * e
        total = new.sum()
        return new / total if total > 0 else np.full_like(new, 1.0 / new.size)

    def read(self, causal: bool, votes: Sequence[frozenset[int]] | None = None,
             extra: Sequence[np.ndarray | None] | None = None) -> list[int]:
        """Speaker index per quote, in reading order.

        ``votes`` are characters a language model named for each quote (E1's
        open question). ``extra`` holds, per quote, further likelihood factors
        over the cast or None: ``dsg.bench.pdnc_ask`` turns a model's choice
        among the graph's own candidates into them. After reading,
        ``self.belief[k]`` is the distribution over speakers the prediction for
        quote k was taken from: before its trailing tag when causal, smoothed
        over the whole book otherwise.
        """
        n, p = self.n, self.p
        alpha = np.full((n, n), 1.0 / (n * (n - 1) or 1))
        np.fill_diagonal(alpha, 0.0)
        spoke: list[tuple[int, np.ndarray]] = []
        i_mass = np.zeros(n)
        done = 0
        preds: list[int] = []
        trace = []
        self.belief: list[np.ndarray] = []
        voices: dict[int, Counter] = {}
        background: Counter = Counter()
        for w in self.words:
            background.update(w)
        if not causal:
            # the whole book is read: every anchored quote trains its speaker's voice
            for j in range(len(self.book.quotes)):
                c = self._anchor(j)
                if c is not None:
                    voices.setdefault(c, Counter()).update(self.words[j])
                    voices[c]["__quotes__"] += 1
        for k, q in enumerate(self.book.quotes):
            done = self._count_names(q.start, done)
            narrator = self._narrator(i_mass)
            prior = self._salience(k, spoke)
            if self.person == "first":
                prior = prior + p.present * narrator / narrator.sum()
                prior = prior / prior.sum()
            e = self._pre_factor(k, narrator)
            own = None if causal else self._anchor(k)
            if own is not None:  # leave the quote's own words out of its speaker's voice
                voices[own].subtract(self.words[k])
                voices[own]["__quotes__"] -= 1
            e = e * self._voice(k, voices, background)
            if own is not None:
                voices[own].update(self.words[k])
                voices[own]["__quotes__"] += 1
            if votes is not None:
                for c in votes[k]:
                    e[c] *= p.vote
            if extra is not None and extra[k] is not None:
                e = e * extra[k]
            partner = np.ones(n)
            for c in self.ev[k].vocative:
                partner[c] *= p.voc_partner
            ev = self.ev[k]
            if causal:
                a_pred = self._step(alpha, ev.link, prior, np.outer(e, partner))
                belief = a_pred.sum(axis=1)
                self.belief.append(belief / belief.sum())
                preds.append(int(belief.argmax()))
                # the trailing tag is read before the next quote: revise
                post = self._tag_factor(ev.post, narrator)
                alpha = a_pred * post[:, None]
                alpha /= alpha.sum()
                c = self._anchor(k)
                if c is not None:
                    voices.setdefault(c, Counter()).update(self.words[k])
                    voices[c]["__quotes__"] += 1
            else:
                emit = np.outer(e * self._tag_factor(ev.post, narrator), partner)
                alpha = self._step(alpha, ev.link, prior, emit)
                trace.append((alpha, ev.link, prior, emit))
            marg = alpha.sum(axis=1)
            spoke.append((k, marg))
            if (ev.post and ev.post.kind == "pron" and ev.post.value == "I") or (
                    ev.pre and ev.pre.kind == "pron" and ev.pre.value == "I"):
                i_mass += marg
        return preds if causal else self._smooth(trace)

    def _smooth(self, trace) -> list[int]:
        """Backward pass: beta[s, o] = P(later evidence | speaker s, interlocutor o)."""
        p, n = self.p, self.n
        beta = np.ones((n, n))
        preds = [0] * len(trace)
        self.belief = [np.empty(0)] * len(trace)
        for k in range(len(trace) - 1, -1, -1):
            post = (trace[k][0] * beta).sum(axis=1)
            self.belief[k] = post / post.sum()
            preds[k] = int(post.argmax())
            if k == 0:
                break
            _a, link, prior, emit = trace[k]
            be = beta * emit  # [s', o']
            # newcomer: (s, o) -> (c, s), c != s
            v = (prior[:, None] * be).sum(axis=0) - prior * np.diag(be)
            newcomer = np.tile(v[:, None], (1, n))
            if link == "turn":
                nb = be.T * p.alt + be * p.cont + newcomer * (1 - p.alt - p.cont)
            else:
                stay = p.same if link == "same" else p.loose
                nb = be * stay + newcomer * (1 - stay)
            beta = nb / nb.sum()
        return preds


# ---------------------------------------------------------------- scoring


@dataclass(slots=True)
class BookScore:
    name: str
    n: int = 0
    correct: int = 0
    by_kind: dict[str, list[int]] = field(default_factory=lambda: {k: [0, 0] for k in KINDS})

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0


def score(book: Book, preds: Sequence[int], only: set[str] | None = None) -> BookScore:
    """Accuracy on the published item set, optionally restricted to quote ids ``only``."""
    s = BookScore(book.name)
    for q, keep, pred in zip(book.quotes, book.scored(), preds, strict=True):
        if not keep or (only is not None and q.id not in only):
            continue
        ok = pred in book.gold(q)
        s.n += 1
        s.correct += ok
        if q.kind in s.by_kind:
            s.by_kind[q.kind][0] += 1
            s.by_kind[q.kind][1] += ok
    return s


def summarize(scores: Sequence[BookScore]) -> dict:
    kinds = {k: [sum(s.by_kind[k][0] for s in scores), sum(s.by_kind[k][1] for s in scores)]
             for k in KINDS}
    n = sum(s.n for s in scores)
    return {
        "novels": len(scores),
        "quotes": n,
        "macro": sum(s.accuracy for s in scores) / len(scores),
        "micro": sum(s.correct for s in scores) / n,
        "by_kind_micro": {k: (v[1] / v[0] if v[0] else None) for k, v in kinds.items()},
        "per_novel": {s.name: round(s.accuracy, 4) for s in scores},
    }


def load_votes(path: Path, condition: str) -> dict[str, dict[str, str | None]]:
    """A saved E1 run's choices for one condition: {novel: {quote id: name}}.

    The E1 runner stored every raw reply with its quote id; they are parsed here
    with the runner's own parser, so a vote is exactly what E1 scored.
    """
    from dsg.eval.attribution_run import parse_answer

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, dict[str, str | None]] = {}
    for novel, payload in raw["raw"].items():
        cands = raw["meta"][novel]["candidates"]
        pairs = zip(payload["keys"], payload["replies"], strict=True)
        out[novel] = {qid: parse_answer(reply, cands)
                      for (cond, qid, _gold, _kind), reply in pairs if cond == condition}
    return out


def vote_indices(book: Book, choices: dict[str, str | None]) -> list[frozenset[int]]:
    """Map named choices onto the cast indices that own the name (E1's matching).

    A name several characters share votes for all of them, which is how E1's
    scorer reads it; an unknown name is no vote.
    """
    from dsg.eval.attribution import normalise_name

    by_alias: dict[str, set[int]] = {}
    for i, c in enumerate(book.cast):
        for a in c.aliases | {c.name}:
            by_alias.setdefault(normalise_name(a), set()).add(i)
    return [frozenset(by_alias.get(normalise_name(choices.get(q.id) or ""), ()))
            for q in book.quotes]


def _score_one(job: tuple) -> BookScore:
    name, mode, params, root, votes, only, metadata, cast = job
    book = with_cast(load_book(root / name, _index()), cast)
    v = vote_indices(book, votes) if votes is not None else None
    preds = Reader(book, params, metadata).read(causal=(mode == "causal"), votes=v)
    return score(book, preds, only=only)


def run(names: Sequence[str], mode: str, params: Params | None = None, root: Path = ROOT,
        votes: dict[str, dict[str, str | None]] | None = None,
        items: dict[str, set[str]] | None = None, workers: int = 1,
        metadata: str = "text", cast: str = "full") -> dict:
    """Score one reading mode. ``items`` restricts scoring (not reading) to quote ids."""
    params = PRESETS[mode] if params is None else params
    jobs = [(name, mode, params, root, (votes or {}).get(name) if votes else None,
             None if items is None else items.get(name, set()), metadata, cast)
            for name in names]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(_score_one, jobs))
    else:
        scores = [_score_one(job) for job in jobs]
    return summarize(scores)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dsg.bench.pdnc_dialogue",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--mode", choices=("full", "causal", "both"), default="both")
    ap.add_argument("--novels", nargs="*", default=None)
    ap.add_argument("--votes", default=None,
                    help="a saved E1 raw file (path or hub manifest name) whose replies vote")
    ap.add_argument("--vote-causal", default="text-causal",
                    help="the E1 condition that votes in causal mode")
    ap.add_argument("--vote-full", default="oracle-noncausal",
                    help="the E1 condition that votes in full mode")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cast", choices=("full", "speaking"), default="full",
                    help="PDNC's whole character list, or only the characters who speak "
                         "(the candidate set of the published whole-text protocol)")
    ap.add_argument("--metadata", choices=("text", "gold"), default="text",
                    help="infer genders and narrative person from the text, or read PDNC's")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    votes = {}
    if args.votes:
        from dsg.eval.e1_artifacts import resolve

        path = resolve(args.votes)
        votes = {"causal": load_votes(path, args.vote_causal),
                 "full": load_votes(path, args.vote_full)}
    books = args.novels or published(args.root)
    modes = ("full", "causal") if args.mode == "both" else (args.mode,)
    result: dict = {"protocol": {"novels": books, "min_quotes": MIN_QUOTES,
                                 "average": "macro over novels", "metadata": args.metadata,
                                 "cast": args.cast},
                    "votes": None if not args.votes else {
                        "file": str(args.votes), "causal": args.vote_causal,
                        "full": args.vote_full}}
    for mode in modes:
        common = {"root": args.root, "workers": args.workers, "metadata": args.metadata,
                  "cast": args.cast}
        runs = {"params": asdict(PRESETS[mode]), "graph": run(books, mode, **common)}
        if votes:
            # the E1 run scored only quotes whose speaker is a main name; score
            # those same quotes, with and without its replies as votes
            items = {n: set(v) for n, v in votes[mode].items()}
            runs["graph_e1_items"] = run(books, mode, items=items, **common)
            runs["graph_votes_e1_items"] = run(books, mode, votes=votes[mode], items=items,
                                               **common)
        result[mode] = runs
        for label, r in runs.items():
            if label == "params":
                continue
            kinds = " ".join(f"{k} {v:.3f}" for k, v in r["by_kind_micro"].items()
                             if v is not None)
            print(f"{mode:6s} {label:22s} macro {r['macro']:.4f} micro {r['micro']:.4f} | "
                  f"{kinds}", file=sys.stderr, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Book", "Character", "Evidence", "Names", "Params", "Quote", "Reader", "Tag",
           "clause_after", "clause_before", "evidence", "load_book", "load_votes", "published",
           "replace", "run", "score", "speaking_cast", "summarize", "tag_in", "vote_indices",
           "with_cast"]
