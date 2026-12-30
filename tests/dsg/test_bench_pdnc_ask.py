"""Graph proposes, model decides: passages, options, letter probabilities and evidence."""

from __future__ import annotations

import math

import numpy as np

from dsg.bench import pdnc_ask as pa
from dsg.bench import pdnc_dialogue as pd
from tests.dsg.test_bench_pdnc_dialogue import CAST, EXCHANGE, names, toy_book


class ScriptedModel:
    """Answers every question with fixed letter log-probabilities."""

    def __init__(self, probs: dict[str, float]) -> None:
        self.probs, self.prompts = probs, []
        self.calls = self.hits = 0

    def ask_logprobs(self, messages, *, top=10, max_tokens=1, think=False):
        self.prompts.append(messages[0]["content"])
        self.calls += 1
        best = max(self.probs, key=self.probs.get)
        return best, [[(t, math.log(p)) for t, p in self.probs.items()]]


def test_the_passage_marks_every_quote_and_names_the_known_speakers():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)
    a, b = pa.window(book, 2)
    passage, number = pa.render(book, 2, {0: 0, 1: 1}, a, b)
    assert number == 3
    assert '[Q1: Elizabeth] "Where are you going?"' in passage
    assert '[Q2: Darcy] "To town,"' in passage
    assert '[Q3: ?] "Why?"' in passage
    assert '[Q4] "Business."' in passage


def test_a_mark_goes_before_an_opening_quotation_mark_left_outside_the_span():
    text = 'Darcy bowed. \u201cGood day.\u201d'
    start = text.index("Good")
    quote = pd.Quote("0", ((start, text.index("\u201d")),), "Darcy", "Implicit")
    book = pd.Book("Toy", text, CAST, (quote,))
    passage, _ = pa.render(book, 0, {}, 0, len(text))
    assert passage == "Darcy bowed. [Q1: ?] \u201cGood day.\u201d"


def test_the_window_never_cuts_a_quote_in_two():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)
    a, b = pa.window(book, 3, before=5, after=2)
    for q in book.quotes:
        assert not (q.start < a < q.end) and not (q.start < b < q.end)


def test_options_are_the_graphs_best_in_alphabetical_order():
    book = toy_book(EXCHANGE, ["Elizabeth", "Darcy"] * 3)
    belief = np.array([0.5, 0.1, 0.4])  # Elizabeth, Darcy, Jane
    assert pa.candidates(book, belief, 2) == (0, 2)  # Elizabeth before Jane
    assert pa.candidates(book, belief, 3) == (1, 0, 2)  # Darcy, Elizabeth, Jane


def test_letter_probabilities_come_from_the_first_tokens_alternatives():
    top = [("B", math.log(0.6)), (" A", math.log(0.2)), ("Based", math.log(0.1)),
           ("E", math.log(0.1))]
    probs = pa.letter_probs(top, 3)  # A, B and "someone else" (C)
    assert probs is not None
    assert np.allclose(probs, [0.25, 0.75, 0.0])
    assert pa.letter_probs([("The", -0.1)], 3) is None


def test_an_answer_scales_candidates_by_their_letter_and_the_rest_by_someone_else():
    f = pa.factors(4, (2, 0), [0.7, 0.2, 0.1], gamma=1.0, floor=0.0)
    assert np.allclose(f, [0.2, 0.1, 0.7, 0.1])
    assert np.allclose(pa.factors(4, (2, 0), [0.7, 0.2, 0.1], gamma=0.0, floor=0.0), 1.0)


def test_only_uncertain_quotes_are_asked_and_the_answers_steer_the_graph():
    # Jane speaks the untagged third quote; the graph's turn-taking says Elizabeth
    paragraphs = ["Elizabeth, Darcy and Jane walked in the garden.",
                  '"Where are you going?" said Elizabeth.',
                  '"To town," said Darcy.',
                  '"Why?"']
    book = toy_book(paragraphs, ["Elizabeth", "Darcy", "Jane"])
    reader = pd.Reader(book, pd.PRESETS["full"])
    graph = reader.read(causal=False)
    assert graph[2] == names("Elizabeth")[0]
    qs = pa.questions(book, reader.belief, tau=0.99)
    assert [q.quote for q in qs] == ["2"]
    letter = "ABCDE"[qs[0].options.index(names("Jane")[0])]
    model = ScriptedModel({letter: 0.9, "E": 0.1})
    answers = pa.ask_book(book, model, tau=0.99)
    assert set(answers) == {"2"}
    assert "Who speaks quotation Q3" in model.prompts[0]
    extra = pa._extra(book, answers, gamma=1.0, floor=0.01)
    assert extra[0] is None and extra[1] is None
    preds = pd.Reader(book, pd.PRESETS["full"]).read(causal=False, extra=extra)
    assert preds == names("Elizabeth", "Darcy", "Jane")
