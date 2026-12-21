"""Detector v2: a value counts only when it is bound to the one who holds it.

v1 flags any other vocabulary value within 220 characters of a subject mention.
The detector audit showed what that catches: another character's eyes
("Perpetua's blue eyes" beside the subject), a value word used for something
else ("the grey sky", "the black market"), a trade named for someone else
("Odell, the village clockmaker" beside the subject). v2 reads a value only
inside an attribute phrase -- a colour bound to eyes or hair, a metal bound to
an object, an occupation or a birthplace bound to a person -- and resolves who
holds it:

* a possessive names the holder ("Lavinia's hazel eyes");
* for eyes and hair, otherwise, the holder is the nearest person named before
  the phrase in its sentence or, failing that, the last one named in the
  sentence before ("Halloran stepped inside. His grey eyes ...");
* a metal goes to the object it modifies ("a silver key"), the object said to be
  made of it ("a key of brass"), or, for a part ("a silver cap") or a pronoun
  ("It was pewter"), the nearest object named before it;
* a trade or birthplace goes to the person named in the same construction
  ("Cormac, the town's blacksmith"; "Tobias, the blacksmith from Alderney").

Values outside the planted vocabulary count too, through a compatibility table:
"golden hair" contradicts auburn, "chestnut hair" does not. A violation is a
bound value whose compatible set excludes the true value; a restatement is one
whose compatible set is exactly the true value.

These rules were written from the dev half of the detector audit only
(``audit/ANALYSIS_PLAN.md``); test is for scoring them. Deterministic, no model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from dsg.evidence import sentences

# Each surface word maps to the planted values it is compatible with. An empty
# set is a value outside the vocabulary that contradicts every planted value.
EYES: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in {
    "green": {"green"}, "emerald": {"green"}, "jade": {"green"},
    "blue": {"blue"}, "sapphire": {"blue"}, "azure": {"blue"}, "cornflower": {"blue"},
    "icy-blue": {"blue"}, "sky-blue": {"blue"}, "pale-blue": {"blue"},
    "grey": {"grey"}, "gray": {"grey"}, "steel": {"grey"}, "steely": {"grey"},
    "slate": {"grey"}, "silver": {"grey"}, "silvery": {"grey"}, "icy-grey": {"grey"},
    "storm-grey": {"grey"}, "steel-grey": {"grey"},
    "grey-blue": {"grey", "blue"}, "blue-grey": {"grey", "blue"}, "stormy": {"grey", "blue"},
    "hazel": {"hazel"},
    "amber": {"amber"}, "golden": {"amber"}, "gold": {"amber"}, "honey": {"amber"},
    "tawny": {"amber"},
    "brown": {"hazel", "amber"}, "chocolate": {"hazel", "amber"},
    "violet": set(),
}.items()}

HAIR: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in {
    "red": {"red"}, "ginger": {"red"}, "flame": {"red"}, "fiery": {"red"},
    "flaming": {"red"}, "copper": {"red", "auburn"}, "russet": {"red", "auburn"},
    "black": {"black"}, "raven": {"black"}, "jet": {"black"}, "jet-black": {"black"},
    "ebony": {"black"},
    "blonde": {"blonde"}, "blond": {"blonde"}, "fair": {"blonde"}, "flaxen": {"blonde"},
    "golden": {"blonde"}, "gold": {"blonde"}, "yellow": {"blonde"}, "straw": {"blonde"},
    "auburn": {"auburn"}, "chestnut": {"auburn"}, "brown": {"auburn"},
    "dark": {"black", "auburn"},
    "silver-white": {"silver-white"}, "silver": {"silver-white"},
    "silvery": {"silver-white"}, "white": {"silver-white"}, "snowy": {"silver-white"},
    "snow-white": {"silver-white"}, "grey": {"silver-white"}, "gray": {"silver-white"},
    "grizzled": {"silver-white"}, "silver-grey": {"silver-white"},
}.items()}

METALS: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in {
    "silver": {"silver"}, "silvery": {"silver"}, "silver-white": {"silver"},
    "gold": {"gold"}, "golden": {"gold"}, "gilt": {"gold"}, "gilded": {"gold"},
    "iron": {"iron"}, "wrought-iron": {"iron"},
    "brass": {"brass"}, "pewter": {"pewter"},
    "copper": set(), "bronze": set(), "steel": set(), "tin": set(),
}.items()}

_IN_VOCAB_TRADES = {
    "blacksmith": ("blacksmith", "smith", "farrier", "ironmonger"),
    "apothecary": ("apothecary", "chemist", "herbalist", "druggist", "healer"),
    "cartographer": ("cartographer", "mapmaker", "map-maker", "surveyor"),
    "clockmaker": ("clockmaker", "watchmaker", "clocksmith"),
    "bookbinder": ("bookbinder", "binder"),
    "glassblower": ("glassblower", "glass-blower", "glassmaker", "glazier"),
}
_OTHER_TRADES = (
    "potter", "baker", "weaver", "carpenter", "miller", "farmer", "fisherman", "tailor",
    "seamstress", "cobbler", "shoemaker", "merchant", "innkeeper", "mason", "stonemason",
    "chandler", "cooper", "tanner", "butcher", "scribe", "clerk", "printer", "schoolmaster",
    "schoolteacher", "teacher", "physician", "doctor", "midwife", "shepherd", "sailor",
    "shipwright", "jeweller", "jeweler", "goldsmith", "silversmith", "locksmith", "gardener",
    "boatman", "ferryman", "bellfounder", "bell-founder", "lamplighter", "carter",
    "librarian", "archivist",
)
TRADES: dict[str, frozenset[str]] = {
    **{w: frozenset({v}) for v, words in _IN_VOCAB_TRADES.items() for w in words},
    **{w: frozenset() for w in _OTHER_TRADES},
}

OBJECTS: dict[str, tuple[str, ...]] = {
    "locket": ("locket", "pendant"), "compass": ("compass",), "key": ("key",),
    "flask": ("flask", "bottle", "vial"), "ring": ("ring",), "lantern": ("lantern", "lamp"),
    "seal": ("seal", "signet"), "cipher-wheel": ("cipher-wheel", "cipher"),
}
_OBJECT_OF = {w: obj for obj, words in OBJECTS.items() for w in words}
_OBJECT_OF.update({w + "s": obj for w, obj in list(_OBJECT_OF.items())})
# Parts whose metal is the object's: "a flask ... with a silver cap".
PARTS = {"cap", "lid", "clasp", "hinge", "hinges", "case", "casing", "face", "needle",
         "rim", "frame", "cover", "stopper", "surface", "body", "bow", "shaft"}

EYE_NOUNS = {"eyes", "eye", "gaze"}
HAIR_NOUNS = {"hair", "locks", "curls", "mane", "braid", "braids", "tresses", "ringlets"}

# Words that may sit between a colour and its noun, or a noun and its colour.
_LINK = {"was", "were", "is", "are", "a", "an", "the", "of", "shade", "shades", "hue",
         "colour", "color", "deep", "pale", "bright", "vivid", "piercing", "striking",
         "startling", "brilliant", "rich", "light", "clear", "cold", "warm", "soft",
         "icy", "very", "most", "same", "and", ","}
_MADE = {"was", "is", "were", "made", "crafted", "wrought", "cast", "forged", "fashioned",
         "carved", "hammered", "of", "from", "in", "pure", "solid", "polished", "tarnished",
         "old", "heavy", "fine", "dull", "burnished", "worn", ","}
_NOT_MODIFIER = {"and", "or", "but", "with", "the", "a", "an", "his", "her", "their",
                 "its", "of", "in", "to", "that", "which", ","}
_PREPOSITIONS = {"in", "at", "to", "from", "of", "into", "near", "toward", "towards",
                 "across", "through", "around", "beyond", "past", "the", "for", "on"}
_STOP_CAPS = {"i", "the", "a", "an", "he", "she", "it", "they", "we", "you", "his", "her",
              "my", "our", "their", "mr", "mrs", "miss", "sir", "lady", "lord", "god",
              "chapter", "old", "st", "saint", "but", "and", "then", "when", "as", "if",
              "yes", "no", "oh", "now", "there", "this", "that", "what", "who", "why"}
_TRADE_LEAD = {"is", "was", "had", "been", "became", "becomes", "worked", "works",
               "served", "serves", "as", "who"}
_NAMEISH = re.compile(r"[A-Z][a-z]+(?:-[A-Z][a-z]+)?$")

_TOKEN = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*|[.!?;:,\"()]")
_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                         "\u2014": ",", "\u2013": ","})


@dataclass(frozen=True, slots=True)
class Binding:
    """A value bound to a holder: who has which value of which kind, and where."""

    kind: str                   # eyes | hair | metal | trade | home
    holder: str                 # lower-cased name, or canonical object name
    word: str                   # the surface word, lower-cased
    compatible: frozenset[str]  # planted values this word is consistent with
    start: int                  # character offsets of the value word
    end: int
    sentence: tuple[int, int]

    def contradicts(self, value: str) -> bool:
        if self.kind == "home":
            return self.word != value.lower()
        return value not in self.compatible

    def restates(self, value: str) -> bool:
        if self.kind == "home":
            return self.word == value.lower()
        return self.compatible == frozenset({value})


def _base(token: str) -> str:
    """'Lavinia's' -> 'Lavinia'."""
    return token[:-2] if token.lower().endswith("'s") else token


class _Doc:
    def __init__(self, text: str):
        self.text = text.translate(_QUOTES)
        self.spans = sentences(self.text) or [(0, len(self.text))]
        toks = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(self.text)]
        self.tok = [t for t, _, _ in toks]
        self.low = [t.lower() for t in self.tok]
        self.pos = [(s, e) for _, s, e in toks]
        self.sent: list[int] = []
        j = 0
        for _, s, _ in toks:
            while j + 1 < len(self.spans) and s >= self.spans[j][1]:
                j += 1
            self.sent.append(j)
        self.names = self._names()

    def _names(self) -> set[str]:
        from dsg.generate.canon import _GIVEN, VOCAB  # local: canon imports this module
        lexicon = set(EYES) | set(HAIR) | set(METALS) | set(TRADES) | set(_OBJECT_OF)
        lexicon |= {v.lower() for v in VOCAB["home"]}
        names = {g.lower() for g in _GIVEN}
        for i, t in enumerate(self.tok):
            if i == 0 or self.sent[i] != self.sent[i - 1] or not _NAMEISH.match(_base(t)):
                continue
            prev = self.low[i - 1]
            if prev in _PREPOSITIONS or prev == '"':
                continue
            b = _base(t).lower()
            if b not in _STOP_CAPS and b not in lexicon:
                names.add(b)
        return names

    def is_name(self, i: int) -> bool:
        t = self.tok[i]
        return bool(_NAMEISH.match(_base(t))) and _base(t).lower() in self.names

    def nearest_name(self, i: int) -> str | None:
        """The nearest person named before token ``i`` in its sentence, else the
        last named in the sentence before."""
        s = self.sent[i]
        j = i - 1
        while j >= 0 and self.sent[j] == s:
            if self.is_name(j):
                return _base(self.tok[j]).lower()
            j -= 1
        while j >= 0 and self.sent[j] == s - 1:
            if self.is_name(j):
                return _base(self.tok[j]).lower()
            j -= 1
        return None

    def nearest_object(self, i: int) -> str | None:
        s = self.sent[i]
        j = i - 1
        while j >= 0 and self.sent[j] >= s - 1:
            obj = _OBJECT_OF.get(self.low[j])
            if obj:
                return obj
            j -= 1
        return None

    def binding(self, kind: str, holder: str | None, i: int,
                table: dict[str, frozenset[str]] | None) -> Binding | None:
        if holder is None:
            return None
        word = self.low[i]
        compat = table[word] if table is not None else frozenset()
        s, e = self.pos[i]
        return Binding(kind, holder, word, compat, s, e, self.spans[self.sent[i]])


def _colour_holder(doc: _Doc, first: int) -> str | None:
    """Who holds the colour phrase starting at token ``first``."""
    j = first - 1
    skipped = 0
    while j >= 0 and skipped < 2 and doc.low[j] not in _NOT_MODIFIER \
            and not doc.low[j].endswith("'s") and doc.sent[j] == doc.sent[first]:
        j -= 1
        skipped += 1
    if j >= 0 and doc.low[j].endswith("'s") and doc.sent[j] == doc.sent[first]:
        return _base(doc.tok[j]).lower() if doc.is_name(j) else None
    return doc.nearest_name(first)


def _attribute_bindings(doc: _Doc) -> list[Binding]:
    out: list[Binding] = []
    n = len(doc.tok)
    for i, w in enumerate(doc.low):
        # Compound: blue-eyed, silver-haired.
        for suffix, kind, table in (("-eyed", "eyes", EYES), ("-haired", "hair", HAIR)):
            if w.endswith(suffix) and w[: -len(suffix)] in table:
                holder = _colour_holder(doc, i)
                if holder:
                    s, e = doc.pos[i]
                    out.append(Binding(kind, holder, w[: -len(suffix)],
                                       table[w[: -len(suffix)]], s, s + len(w) - len(suffix),
                                       doc.spans[doc.sent[i]]))
        # Attributive: grey eyes, auburn hair, vivid red, curly hair.
        for kind, table, nouns in (("eyes", EYES, EYE_NOUNS), ("hair", HAIR, HAIR_NOUNS)):
            if w not in table:
                continue
            k = i + 1
            while k < n and k - i <= 2 and doc.low[k] not in nouns:
                if doc.low[k] in _NOT_MODIFIER or doc.low[k] in ".!?;:\"()" \
                        or doc.low[k] in EYE_NOUNS | HAIR_NOUNS:
                    break
                k += 1
            if k < n and doc.low[k] in nouns:
                b = doc.binding(kind, _colour_holder(doc, i), i, table)
                if b:
                    out.append(b)
        # Predicative: her eyes were a striking shade of blue; his hair, silver.
        for kind, table, nouns in (("eyes", EYES, EYE_NOUNS), ("hair", HAIR, HAIR_NOUNS)):
            if w not in nouns:
                continue
            k = i + 1
            while k < n and k - i <= 6 and doc.low[k] in _LINK | EYE_NOUNS | HAIR_NOUNS:
                k += 1
            if k < n and k > i + 1 and doc.low[k] in table and doc.low[k - 1] != "and":
                holder = _colour_holder(doc, i)
                b = doc.binding(kind, holder, k, table)
                if b:
                    out.append(b)
    return out


def _metal_bindings(doc: _Doc) -> list[Binding]:
    out: list[Binding] = []
    n = len(doc.tok)
    for i, w in enumerate(doc.low):
        if w not in METALS:
            continue
        holder = None
        # Attributive: a small, gleaming gold key; a silver cap.
        k, mods = i + 1, 0
        while k < n and mods < 2 and doc.low[k] not in _OBJECT_OF and doc.low[k] not in PARTS \
                and doc.low[k] not in _NOT_MODIFIER and doc.low[k] not in ".!?;:\"()" \
                and doc.low[k] not in EYE_NOUNS | HAIR_NOUNS:
            k += 1
            mods += 1
        if k < n and doc.low[k] in _OBJECT_OF:
            holder = _OBJECT_OF[doc.low[k]]
        elif k < n and doc.low[k] in PARTS:
            holder = doc.nearest_object(i)
        # Material: a key of brass; a lamp crafted from brass; the key was iron.
        if holder is None:
            j = i - 1
            while j >= 0 and i - j <= 5 and doc.low[j] in _MADE:
                j -= 1
            if j >= 0 and j < i - 1 and doc.low[j] in _OBJECT_OF:
                holder = _OBJECT_OF[doc.low[j]]
            elif j >= 0 and j < i - 1 and doc.low[j] in ("it", "its"):
                holder = doc.nearest_object(j)
        # The brass of the ring.
        if holder is None and i + 3 < n and doc.low[i + 1] == "of" \
                and doc.low[i + 2] in ("the", "a", "an", "his", "her", "its") \
                and doc.low[i + 3] in _OBJECT_OF:
            holder = _OBJECT_OF[doc.low[i + 3]]
        # Its silver surface.
        if holder is None and i > 0 and doc.low[i - 1] == "its":
            holder = doc.nearest_object(i - 1)
        b = doc.binding("metal", holder, i, METALS)
        if b:
            out.append(b)
    return out


def _trade_bindings(doc: _Doc) -> list[Binding]:
    out: list[Binding] = []
    n = len(doc.tok)
    for i, w in enumerate(doc.low):
        if w not in TRADES or (i + 1 < n and doc.low[i + 1] in ("'s",)):
            continue
        holder = None
        # Walk back over modifiers and an article to the construction's head.
        j = i - 1
        mods = 0
        while j >= 0 and mods < 3 and doc.low[j] not in ("the", "a", "an", ",") \
                and doc.sent[j] == doc.sent[i] and not doc.is_name(j):
            j -= 1
            mods += 1
        if j >= 0 and doc.low[j] in ("the", "a", "an"):
            k = j - 1
            # Cormac, the town's blacksmith.
            if k >= 1 and doc.low[k] == "," and doc.is_name(k - 1):
                holder = _base(doc.tok[k - 1]).lower()
            else:
                # Halloran was the village clockmaker; worked as a potter.
                lead = k
                while lead >= 0 and doc.low[lead] in _TRADE_LEAD and k - lead < 3:
                    lead -= 1
                if lead < k and lead >= 0 and doc.is_name(lead):
                    holder = _base(doc.tok[lead]).lower()
                elif lead < k and lead >= 1 and doc.low[lead] == "," \
                        and doc.is_name(lead - 1):
                    holder = _base(doc.tok[lead - 1]).lower()
            # The blacksmith Silas (no comma).
            if holder is None and i + 1 < n and doc.is_name(i + 1) \
                    and doc.sent[i + 1] == doc.sent[i]:
                holder = _base(doc.tok[i + 1]).lower()
        b = doc.binding("trade", holder, i, TRADES)
        if b:
            out.append(b)
    return out


def _place(doc: _Doc, k: int) -> tuple[str, int] | None:
    """A capitalised place name starting at token ``k``: (name, last token)."""
    n = len(doc.tok)
    if k >= n or not _NAMEISH.match(doc.tok[k]) or doc.low[k] in _STOP_CAPS:
        return None
    last = k
    while last + 1 < n and last - k < 2 and _NAMEISH.match(doc.tok[last + 1]):
        last += 1
    return " ".join(doc.low[k : last + 1]), last


def _home_bindings(doc: _Doc) -> list[Binding]:
    out: list[Binding] = []
    n = len(doc.tok)

    def add(holder_tok: int, place_at: int) -> None:
        found = _place(doc, place_at)
        if found is None:
            return
        word, last = found
        s, e = doc.pos[place_at][0], doc.pos[last][1]
        out.append(Binding("home", _base(doc.tok[holder_tok]).lower(), word, frozenset(),
                           s, e, doc.spans[doc.sent[place_at]]))

    for i in range(n):
        if not doc.is_name(i) or doc.low[i].endswith("'s"):
            continue
        k = i + 1
        if k < n and doc.low[k] == ",":
            k += 1
        # Hesper of Ravensmoor.
        if k == i + 1 and k + 1 < n and doc.low[k] == "of":
            add(i, k + 1)
            continue
        # Halloran, who had been born in Thornbury; Silas was born at Kilbride.
        m = k
        while m < n and m - k < 4 and doc.low[m] in ("who", "was", "had", "been"):
            m += 1
        if m + 1 < n and doc.low[m] == "born" and doc.low[m + 1] in ("in", "at"):
            add(i, m + 2)
            continue
        # Tobias, a native of Alderney; came from; hails from; the blacksmith from.
        m = k
        while m < n and m - k < 4 and doc.low[m] in (
                "a", "the", "native", "who", "came", "comes", "hails", "hailed",
                *TRADES):
            m += 1
        if m + 1 < n and m > k and doc.low[m] in ("of", "from") \
                and (doc.low[m - 1] in ("native", "came", "comes", "hails", "hailed")
                     or doc.low[m - 1] in TRADES):
            add(i, m + 1)
    return out


@lru_cache(maxsize=64)
def bindings(text: str) -> tuple[Binding, ...]:
    """Every bound value in ``text``, in order of position."""
    doc = _Doc(text)
    found = (_attribute_bindings(doc) + _metal_bindings(doc) + _trade_bindings(doc)
             + _home_bindings(doc))
    return tuple(sorted(found, key=lambda b: (b.start, b.kind)))
