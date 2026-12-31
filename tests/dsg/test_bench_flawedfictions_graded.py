"""The graded FlawedFictions judge: pair mapping, threshold choice, scoring."""

import json
import re

from dsg.bench import flawedfictions as ff
from dsg.bench import flawedfictions_graded as fg


def _story(error: bool) -> ff.Story:
    html = ("Anna had only one brother. They lived by the sea for many years. "
            "Anna's two brothers waved from the boat.")
    return ff.Story("s1" if error else "s2", html, error,
                    ("Anna's two brothers waved from the boat.",) if error else (),
                    ("Anna had only one brother.",) if error else ())


class Fake:
    """Proposes sentences 1 and 3, never lets the authors' prompt answer, rates as told."""

    def __init__(self, mark: int) -> None:
        self.mark = mark

    def ask(self, messages, *, max_tokens=0, temperature=0.0, seed=0, think=False, schema=None):
        if schema is ff.PROPOSE_SCHEMA:
            return json.dumps({"pairs": [{"later": 3, "earlier": 1}]})
        if schema is fg.JUDGE_SCHEMA:
            return json.dumps({"likelihood": self.mark})
        return ""


def test_graded_localises_and_scores(monkeypatch):
    # CI has neither nltk nor the benchmark's files. These sentences need no more than a
    # split at full stops, and Fake ignores the authors' prompt.
    monkeypatch.setattr(ff, "sentences", lambda text: re.split(r"(?<=\.)\s+", text.strip()))
    monkeypatch.setattr(ff, "official_prompt", lambda story: story.html)
    row = fg.run([_story(True)], Fake(80), "graded")[0]
    assert row["score"] == 0.8
    assert row["ceeval_if_flagged"] == 1.0
    assert fg.summary([row], 0.5)["ceeval_full"] == 1.0
    assert fg.summary([row], 0.9)["accuracy"] == 0.0


def test_unmatched_quotes_map_to_no_sentence():
    lines = ["Anna had only one brother.", "They lived by the sea."]
    assert fg._match(["Anna had only one brother."], lines) == [1]
    assert fg._match(["A sentence that is not in the story."], lines) == []


def test_bar_separates_dev_and_clean_story_scores_when_not_flagged():
    rows = [{"score": 0.9, "error": True, "ceeval_if_flagged": 1.0},
            {"score": 0.2, "error": False, "ceeval_if_flagged": 0.0}]
    bar = fg.choose_bar(rows)
    assert 0.2 < bar <= 0.9
    assert fg.summary(rows, bar) == {"stories": 2, "accuracy": 1.0, "ceeval_full": 1.0,
                                     "recall": 1.0, "false_positive_rate": 0.0}
