"""The laptop generation driver, against a scripted model: no server, no GPU."""

from __future__ import annotations

import json
import urllib.error

import pytest

from dsg.generate import local
from dsg.generate.canon import build_premises
from dsg.generate.score import score_runs


class FakeOllama:
    """Answers like a writer that gets the first planted eye colour wrong in
    chapter 2 unless it is told the canon in a repair note."""

    model = "fake"
    num_ctx = 4096

    def __init__(self, premise):
        self.premise = premise
        self.calls = self.hits = self.retries = 0
        self.fact = next(f for f in premise.canon if f.kind == "eyes")

    def chat(self, messages, temperature, top_p, seed, max_tokens):
        self.calls += 1
        user = messages[-1]["content"]
        if user.startswith("Read this chapter"):
            colour = "violet" if "violet eyes" in user else self.fact.value
            return f"FACT | {self.fact.subject} | eye_colour | {colour}", False, 50
        if "contradicted the established canon" in user or "writing chapter 1 " in user:
            return f"{self.fact.subject}'s {self.fact.value} eyes caught the light.", False, 100
        return f"{self.fact.subject}'s violet eyes narrowed.", False, 100


def test_ladder_runs_every_condition_and_records_the_published_schema(tmp_path):
    premises = build_premises(n=1)
    llm = FakeOllama(premises[0])
    out = tmp_path / "run.json"
    payload = local.run_ladder(premises, local.LADDERS["canon"], chapters=2, words=100,
                               llm=llm, out=out, log=lambda _m: None)
    assert json.loads(out.read_text(encoding="utf-8"))["meta"]["chapters_done"] == 2
    assert len(payload["records"]) == 2 * len(local.LADDERS["canon"])
    scores = {s.condition: s for s in score_runs(payload, "v2")}
    assert set(scores) == set(local.LADDERS["canon"])
    # The repair arm was sent back once and fixed; the unguarded arms kept the error.
    assert payload["meta"]["repairs_attempted"] == 1
    assert payload["meta"]["repairs_accepted"] == 1
    assert scores["base:canon-hybrid-repair"].violation_rate == 0.0
    assert scores["base:canon-hybrid"].violation_rate > 0.0


def test_seeded_state_keeps_the_canon_against_contradicting_prose(tmp_path):
    premises = build_premises(n=1)
    llm = FakeOllama(premises[0])
    payload = local.run_ladder(premises, ("base:canon-state", "base:dsg-state"), chapters=2,
                               words=100, llm=llm, out=tmp_path / "r.json",
                               log=lambda _m: None)
    last = {r["condition"]: r for r in payload["records"] if r["chapter"] == 2}
    assert len(last["base:canon-state"]["canon_in_state"]) == len(premises[0].canon)
    assert len(last["base:dsg-state"]["canon_in_state"]) < len(premises[0].canon)


@pytest.mark.parametrize("condition", ["base:last-chapter@bo4-graph", "tuned:dsg-state",
                                       "base:last-chapter~prose"])
def test_conditions_the_laptop_cannot_serve_are_refused(condition):
    with pytest.raises(ValueError):
        local.check_local((condition,))


def test_authored_protection_leaves_unseeded_states_alone():
    """Without AUTHORED facts the calculus behaves exactly as before."""
    from dsg.schemas import Certainty, Op
    from dsg.store import POLICIES, CandidateAssertion, NarrativeState

    state = NarrativeState(POLICIES["dsg-full"])
    state.step(0, 10)
    who = state.observe_entity("Miriam")
    state.apply_assertion(CandidateAssertion(who, "eye_colour", "green", confidence=0.9))
    op = state.apply_assertion(CandidateAssertion(who, "eye_colour", "blue", confidence=0.9))
    assert op is Op.REVISE
    seeded = NarrativeState(POLICIES["dsg-full"])
    seeded.step(0, 10)
    who = seeded.observe_entity("Miriam")
    seeded.apply_assertion(CandidateAssertion(who, "eye_colour", "green",
                                              certainty=Certainty.AUTHORED, confidence=1.0))
    op = seeded.apply_assertion(CandidateAssertion(who, "eye_colour", "blue", confidence=0.9))
    assert op is Op.NOOP and seeded.log[-1].rule == "reject:authored"
    assert [a.object for a in seeded.live_on_slot(who, "eye_colour")] == ["green"]


class _Reply:
    def __init__(self, body: dict):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


def _server(monkeypatch, failures):
    """urlopen that raises each of ``failures`` in turn, then answers."""
    queue = list(failures)
    seen = []

    def urlopen(req, timeout):
        seen.append(req.full_url)
        if queue:
            raise queue.pop(0)
        return _Reply({"message": {"content": "ok"}, "done_reason": "stop",
                       "prompt_eval_count": 7})

    monkeypatch.setattr(local.urllib.request, "urlopen", urlopen)
    return seen


def _http(code):
    return urllib.error.HTTPError("http://x/api/chat", code, "err", None, None)


def _client(tmp_path, waits):
    slept = []
    llm = local.Ollama("m", cache=tmp_path / "c.sqlite", retry_waits=waits,
                       sleep=slept.append)
    return llm, slept


def test_a_server_error_is_retried_after_a_wait(tmp_path, monkeypatch):
    """An out-of-memory 500 from Ollama must not end a run of several hours."""
    seen = _server(monkeypatch, [_http(500), urllib.error.URLError("refused")])
    llm, slept = _client(tmp_path, (1.0, 2.0, 3.0))
    assert llm.chat([{"role": "user", "content": "hi"}], 0.0, 1.0, 0, 8) == ("ok", False, 7)
    assert len(seen) == 3 and slept == [1.0, 2.0] and llm.retries == 2


def test_a_client_error_is_not_retried(tmp_path, monkeypatch):
    seen = _server(monkeypatch, [_http(400)])
    llm, slept = _client(tmp_path, (1.0, 2.0))
    with pytest.raises(urllib.error.HTTPError):
        llm.chat([{"role": "user", "content": "hi"}], 0.0, 1.0, 0, 8)
    assert len(seen) == 1 and slept == []


def test_retries_are_bounded(tmp_path, monkeypatch):
    seen = _server(monkeypatch, [_http(500)] * 5)
    llm, slept = _client(tmp_path, (1.0, 2.0))
    with pytest.raises(urllib.error.HTTPError):
        llm.chat([{"role": "user", "content": "hi"}], 0.0, 1.0, 0, 8)
    assert len(seen) == 3 and slept == [1.0, 2.0]
