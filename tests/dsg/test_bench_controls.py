"""EvolvTrip controls and the FlawedFictions parser, without a model or the data."""

from __future__ import annotations

from dsg.bench import evolvtrip as et
from dsg.bench import flawedfictions as ff

PROMPT = """For the character "S":

QUESTION:
What does S believe?

CANDIDATE CHOICES:
A. Short.
B. A longer, hedged answer.
C. Also short.
D. Short again.

First, identify the triples.
Provide your answer as a JSON object: {"answer": "X"}"""


def _item(answer: str = "B") -> et.Item:
    return et.Item(0, PROMPT, et.options_of(PROMPT), answer, "Book", "S", "Belief")


def test_rotation_moves_the_answer_with_its_option():
    item = _item()
    for k in range(4):
        prompt, gold = et.rotate(item, k)
        assert et.options_of(prompt)[gold] == "A longer, hedged answer."
        assert prompt.endswith('{"answer": "X"}')
    assert [et.rotate(item, k)[1] for k in range(4)] == ["B", "C", "D", "A"]


def test_answer_parsing_takes_the_last_json_letter():
    assert et.parse_answer('Triples...\n{"answer": "C"}') == "C"
    assert et.parse_answer("{answer: b}") == "B"
    assert et.parse_answer('{"answer": "A"} then {"answer": "D"}') == "D"
    assert et.parse_answer("I think B") is None


def test_baselines_report_the_majority_letter_and_the_longest_option():
    items = [_item("B"), _item("B"), _item("C")]
    out = et.baselines(items)
    assert out["always_majority_letter"] == {"letter": "B", "accuracy": 66.67}
    assert out["longest_option"] == 66.67


def test_official_parser_follows_the_authors_rules():
    flagged = ff.parse_official(
        "<response><explanation>x</explanation><error_lines>- Line two.</error_lines>"
        "<contradicted_lines>* Line one.</contradicted_lines>"
        "<decision>There is a continuity error.</decision></response>")
    assert flagged == {"flagged": True, "error_lines": ["Line two."],
                       "contradicted_lines": ["Line one."]}
    clean = ff.parse_official("<response><decision>No continuity error found."
                              "</decision></response>")
    assert clean["flagged"] is False
    # No <response> wrapper, or no decision: the authors count it as no error.
    assert ff.parse_official("There is an error.")["flagged"] is False
    assert ff.parse_official("<response><explanation>x</explanation></response>")[
        "flagged"] is False


def test_listify_reads_li_items_and_lines_as_the_authors_do():
    # Their listify_lines keeps the <li> prefix; matching strips it later.
    assert ff.listify("<li>One.</li><li>Two.</li>") == ["<li>One.", "<li>Two."]
    assert ff.preprocess_sent("<li>One.") == "one"
    assert ff.listify("One.\n\n- Two.") == ["One.", "Two."]
