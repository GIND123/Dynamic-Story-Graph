"""The PDNC dialogue graph on hand-made books: tags, turn-taking and causality."""

from __future__ import annotations

import re

import numpy as np

from dsg.bench import pdnc_dialogue as pd

CAST = (pd.Character("Elizabeth", frozenset({"Elizabeth", "Lizzy"}), "F"),
        pd.Character("Darcy", frozenset({"Darcy", "Mr. Darcy"}), "M"),
        pd.Character("Jane", frozenset({"Jane"}), "F"))


def toy_book(paragraphs: list[str], speakers: list[str], person: str = "third") -> pd.Book:
    """A book whose quotes are the double-quoted stretches, one span each."""
    text = "\n\n".join(paragraphs)
    spans = [(m.start() + 1, m.end() - 1) for m in re.finditer(r'"[^"]*"', text)]
    assert len(spans) == len(speakers)
    quotes = tuple(pd.Quote(str(i), (span,), who, "Implicit")
                   for i, (span, who) in enumerate(zip(spans, speakers, strict=True)))
    return pd.Book("Toy", text, CAST, quotes, person)


def names(*speakers: str) -> list[int]:
    return [[c.name for c in CAST].index(s) for s in speakers]


def test_the_clause_after_a_quote_skips_its_closing_marks_and_stops_at_a_comma():
    assert pd.clause_after('!" said Hall, dipping his fingers.') == "said Hall"
    assert pd.clause_after('," cried Mr. Darcy.') == "cried Mr. Darcy"


def test_the_clause_before_a_quote_must_not_be_another_quotes_tag():
    assert pd.clause_before("Poirot smiled and answered:") == ("Poirot smiled and answered", ":")
    assert pd.clause_before('"Yes," said John,') == ("", "")  # John's tag for "Yes"
    assert pd.clause_before('"Yes," said John:') == (" said John", ":")


def test_tags_name_the_speaker_or_constrain_their_gender():
    n = pd.Names(CAST)
    assert pd.tag_in("said Elizabeth", n) == pd.Tag("name", frozenset({0}))
    assert pd.tag_in("replied Mr. Darcy to Jane", n) == pd.Tag("name", frozenset({1}))
    assert pd.tag_in("he answered", n) == pd.Tag("pron", "M")
    assert pd.tag_in("cried his wife", n) == pd.Tag("pron", "F")
    assert pd.tag_in("Elizabeth walked slowly to the window and looked out", n) is None
    assert pd.lead_tag("Darcy turned to her and said", ",", n) == pd.Tag("name", frozenset({1}))
    assert pd.lead_tag("Jane fell upon him", ":", n) == pd.Tag("name", frozenset({2}))


def test_a_unique_capitalised_word_of_an_alias_names_its_character():
    n = pd.Names((pd.Character("William Rodney", frozenset({"William Rodney"}), "M"),))
    assert [who for _s, _e, who in n.scan("Then Rodney spoke.")] == [frozenset({0})]
    assert n.scan("then rodney spoke") == []


EXCHANGE = ["Elizabeth and Darcy walked in the garden.",
            '"Where are you going?" said Elizabeth.',
            '"To town," said Darcy.',
            '"Why?"',
            '"Business."',
            '"Will you return soon?"',
            '"Perhaps."']


def test_an_untagged_exchange_alternates_between_the_two_speakers():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)
    full = pd.Reader(book).read(causal=False)
    assert full == names("Elizabeth", "Darcy") * 3
    causal = pd.Reader(book).read(causal=True)
    assert causal[1:] == names("Darcy", "Elizabeth", "Darcy", "Elizabeth", "Darcy")


def test_causal_reading_predicts_before_it_reads_the_quotes_own_tag():
    book = toy_book(["Elizabeth sat by the fire. Elizabeth looked at the clock.",
                     '"It is late," said Jane.'], ["Jane"])
    assert pd.Reader(book).read(causal=False) == names("Jane")
    # the tag comes after the quote: a causal reader has only the narration
    assert pd.Reader(book).read(causal=True) == names("Elizabeth")


def test_the_trailing_tag_revises_the_history_before_the_next_quote():
    book = toy_book(["Elizabeth sat by the fire.",
                     '"It is late," said Jane.',
                     '"Not so late."'], ["Jane", "Elizabeth"])
    # quote 0 is mispredicted, then revised by its tag, so the reply goes to Elizabeth
    assert pd.Reader(book).read(causal=True) == names("Elizabeth", "Elizabeth")


def test_a_name_addressed_in_one_turn_speaks_in_the_next():
    book = toy_book(["Jane, Elizabeth and Darcy sat together.",
                     '"What do you think of it, Darcy?" asked Jane.',
                     '"I think it very fine."'], ["Jane", "Darcy"])
    ev = pd.evidence(book, pd.Names(CAST), pd.book_mentions(book, pd.Names(CAST)))
    assert ev[0].vocative == frozenset({1}) and ev[1].link == "turn"
    assert pd.Reader(book).read(causal=True)[1] == names("Darcy")[0]


def test_scoring_keeps_frequent_speakers_and_can_be_restricted():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)
    book = pd.Book(book.name, book.text, book.cast, book.quotes)
    preds = names("Elizabeth", "Darcy") * 3
    # with fewer than MIN_QUOTES quotes, nobody is scored
    assert pd.score(book, preds).n == 0
    many = pd.Book(book.name, book.text, book.cast, book.quotes * 5)
    scored = pd.score(many, preds * 5)
    assert scored.n == 30 and scored.accuracy == 1.0
    assert pd.score(many, preds * 5, only={"0", "1"}).n == 10


def test_votes_name_every_character_an_ambiguous_choice_fits():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)
    votes = pd.vote_indices(book, {"0": "Lizzy", "1": "Mr. Darcy", "2": None})
    assert votes[:3] == [frozenset({0}), frozenset({1}), frozenset()]


def test_gender_comes_from_titles_and_the_pronouns_after_a_name():
    cast = (pd.Character("Mrs. Long", frozenset({"Mrs. Long"}), "F"),
            pd.Character("Tom", frozenset({"Tom"}), "M"),
            pd.Character("Kit", frozenset({"Kit"}), "F"))
    text = ("Tom came in. He sat down.\n\nTom laughed, and his hat fell.\n\n"
            "Kit looked at Tom. Nobody spoke.")
    book = pd.Book("Toy", text, cast, ())
    names = pd.Names(cast)
    assert pd.infer_genders(book, pd.book_mentions(book, names)) == ("F", "M", "U")


def test_first_person_narration_is_read_from_the_narrators_i():
    first = "I went out. I saw the river and I sat by it. " * 3
    third = "She went out. She saw the river and sat by it. " * 3
    quote = '"I am here," she said. '
    for text, person in ((first + quote, "first"), (third + quote, "third")):
        start = text.index('"') + 1
        q = pd.Quote("0", ((start, text.index('"', start)),), "X", "Explicit")
        assert pd.infer_person(pd.Book("Toy", text, CAST, (q,))) == person


def test_an_unknown_gender_half_agrees_with_a_pronoun_tag():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)
    reader = pd.Reader(book)  # genders from the text: only Mr. Darcy's title is known
    assert list(reader.gender) == ["U", "M", "U"]
    he = reader._tag_factor(pd.Tag("pron", "M"), np.ones(3))
    assert he[1] == reader.p.pron and he[0] == he[2] == (reader.p.pron + 1) / 2
    gold = pd.Reader(book, metadata="gold")
    assert list(gold.gender) == ["F", "M", "F"]


def test_the_speaking_cast_drops_characters_who_never_speak():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)  # Jane never speaks
    speaking = pd.speaking_cast(book)
    assert [c.name for c in speaking.cast] == ["Elizabeth", "Darcy"]
    assert pd.with_cast(book, "full") is book
    assert pd.Reader(speaking).read(causal=False) == [0, 1] * 3
