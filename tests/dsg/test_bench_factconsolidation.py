"""FactConsolidation through DSG, against a scripted model: no server, no GPU."""

from __future__ import annotations

import json
import re

from dsg.bench import factconsolidation as fc

FACTS = [
    (0, "The author of Our Mutual Friend is Charles Dickens."),
    (1, "Charles Dickens is married to Catherine Dickens."),
    (2, "Catherine Dickens is a citizen of United Kingdom."),
    (3, "The author of Bleak House is Charles Dickens."),
    (4, "Agatha Christie is a citizen of United Kingdom."),
    (5, "AppleScript was developed by Apple Inc.."),
    (6, "Mac OS was developed by Apple Inc.."),
    (7, "Charles Dickens is married to Agatha Christie."),
    (8, "The author of Our Mutual Friend is Leo Tolstoy."),
    (9, "Leo Tolstoy is married to Sophia Tolstaya."),
    (10, "Sophia Tolstaya is a citizen of Belgium."),
]


class ScriptedModel:
    """Extracts like a careful reader; compiles from a fixed table.

    ``invert`` names relations the extractor reads the wrong way round (as a
    small model reads "The chairperson of A is B" with the person as subject);
    ``same`` is what it answers when asked which slot a newer fact keeps.
    """

    def __init__(self, paths: dict[str, dict] | None = None, invert: tuple[str, ...] = (),
                 same: str = "A") -> None:
        self.paths = paths or {}
        self.invert, self.same = invert, same
        self.steps: dict[str, str] = {}  # walked-so-far -> relation to follow
        self.relation_kinds: dict[str, str] = {}  # relation text -> kind of its value
        self.question_kinds: dict[str, str] = {}  # question -> kind of its answer
        self.choose = ""  # the first candidate walk ending with this text is chosen
        self.extraction_calls = 0
        self.compile_calls: list[str] = []
        self.choices: list[str] = []

    def ask(self, messages, *, max_tokens=512, temperature=0.0, seed=0, think=False,
            schema=None):
        user = messages[-1]["content"]
        if user.startswith("Each numbered statement"):
            self.extraction_calls += 1
            block = user.split("Statements:\n", 1)[1].split("\n\nReply in JSON", 1)[0]
            rows = []
            for line in block.splitlines():
                serial, text = line.split(". ", 1)
                row = _triple(text)
                if row["relation"] in self.invert:
                    row["subject"], row["object"] = f'"{row["object"]}"', row["subject"]
                rows.append({"id": int(serial), **row})
            return json.dumps({"triples": rows})
        if user.startswith("In a list of facts"):
            return json.dumps({"same": self.same})
        if user.startswith("A knowledge base holds facts of the form"):
            return json.dumps({"kind": self.relation_kinds.get(user.split('"')[1], "other")})
        if user.startswith("Read the question and decide"):
            question = user.split("Question: ")[1].split("\n", 1)[0]
            return json.dumps({"kind": self.question_kinds.get(question, "other")})
        if "Candidate walks:" in user:
            walks = re.findall(r"^([A-Z]): (.*)$", user, re.M)
            self.choices.append(user)
            return json.dumps({"walk": next(c for c, w in walks if w.endswith(self.choose))})
        if user.startswith("A question is answered by walking"):
            menu = dict(re.findall(r"^(R\d+): (.*)$", user, re.M))
            want = self.steps.get(user.split("Walked so far: ")[1].split("\n")[0], "DONE")
            return json.dumps({"next": next((rid for rid, rel in menu.items() if rel == want),
                                            "DONE")})
        question = user.split("Question: ")[-1].split("\n", 1)[0]
        self.compile_calls.append(question)
        menu = dict(re.findall(r"^(R\d+): (.*)$", user, re.M))
        want = self.paths[question]
        ids = [next(rid for rid, rel in menu.items() if rel == r) for r in want["path"]]
        return json.dumps({"start": want["start"], "path": ids})


def _triple(text: str) -> dict:
    for rx, rel in (
        (r"^The author of (.+) is (.+)\.$", "author"),
        (r"^(.+) is married to (.+)\.$", "spouse"),
        (r"^(.+) is a citizen of (.+)\.$", "citizenship"),
        (r"^(.+) was developed by (.+)\.$", "developer"),
        (r"^(.+) was created in the country of (.+)\.$", "country of origin"),
        (r"^The capital of (.+) is (.+)\.$", "capital"),
        # a careless reading: the subject takes the word "government" with it
        (r"^The name of the current head of the (.+) is (.+)\.$", "head of government"),
        (r"^The name of the current head of state in (.+) is (.+)\.$", "head of state"),
        (r"^The official language of (.+) is (.+)\.$", "official language"),
    ):
        m = re.match(rx, text)
        if m:
            return {"subject": m[1], "relation": rel, "object": m[2]}
    raise AssertionError(text)


def test_subem_is_memoryagentbench_substring_match():
    assert fc.normalize_answer("The  United Kingdom!") == "united kingdom"
    assert fc.subem("It is the United Kingdom.", ["United Kingdom"])
    assert not fc.subem("Belgium", ["United Kingdom"])
    assert fc.subem("pesäpallo", ["pesäpallo"])
    assert not fc.subem("", ["x"])


def test_parse_facts_reads_the_numbered_list():
    ctx = "Here is a list of facts:\n0. A is a citizen of B.\n1. The author of C is D.\n"
    assert fc.parse_facts(ctx) == [(0, "A is a citizen of B."), (1, "The author of C is D.")]


def test_skeleton_needs_a_content_word_and_unique_spans():
    assert fc.skeleton_of("The author of X Y is Z.", "X Y", "Z") == (
        "The author of {} is {}.", "SO")
    assert fc.skeleton_of("Aristotle's child is Nicomachus.", "Aristotle", "Nicomachus") == (
        "{}'s child is {}.", "SO")
    # Only function words: it would read every 'The ... is ...' statement.
    assert fc.skeleton_of("The chairperson of Fatah is X.", "chairperson of Fatah", "X") is None
    # The object occurs twice, so the split is not determined by the text.
    assert fc.skeleton_of("Italy football is associated with football.", "Italy football",
                          "football") is None


def test_pattern_reads_one_way_only_and_keeps_inner_full_stops():
    grammar = fc.Grammar(min_support=1)
    grammar.observe("{} was developed by {}.", "SO", "developer")
    pattern, subject, obj = grammar.read("AppleScript was developed by Apple Inc..")
    assert (subject, obj) == ("AppleScript", "Apple Inc.")
    assert fc.entity_key(obj) == "apple inc"
    # Two ways to split the statement: the pattern refuses to guess.
    grammar.observe("{} is married to {}.", "SO", "spouse")
    assert grammar.read("A is married to B is married to C.") is None


def test_a_pattern_needs_support_before_it_reads_alone():
    grammar = fc.Grammar(min_support=2)
    grammar.observe("{} is a citizen of {}.", "SO", "citizenship")
    assert grammar.read("A is a citizen of B.") is None
    grammar.observe("{} is a citizen of {}.", "SO", "citizenship")
    assert grammar.read("A is a citizen of B.")[1:] == ("A", "B")


def test_extraction_calls_the_model_only_until_patterns_take_over():
    model = ScriptedModel()
    ext = fc.extract(FACTS, model, batch_size=4)
    assert not ext.unread and len(ext.triples) == len(FACTS)
    assert ext.statements_to_model < len(FACTS)
    assert sum(t.source == "pattern" for t in ext.triples) == len(FACTS)


def test_a_later_fact_supersedes_and_the_walk_sees_only_believed_values():
    ext = fc.extract(FACTS, ScriptedModel(), batch_size=4)
    state = fc.build_state(ext.triples)
    ops = state.op_counts()
    assert ops["supersede"] == 2  # Dickens' spouse; the author of Our Mutual Friend
    author = next(p.predicate for p in ext.grammar.patterns.values() if p.label == "author")
    spouse = next(p.predicate for p in ext.grammar.patterns.values() if p.label == "spouse")
    citizen = next(p.predicate for p in ext.grammar.patterns.values()
                   if p.label == "citizenship")
    w = fc.walk(state, "our mutual friend", [author, spouse, citizen])
    assert w.answer == "Belgium"
    assert w.nodes == ["our mutual friend", "Leo Tolstoy", "Sophia Tolstaya", "Belgium"]
    assert fc.walk(state, "bleak house", [author, spouse, citizen]).answer == "United Kingdom"
    # A slot the state has no fact for stops the walk.
    assert fc.walk(state, "belgium", [author]).failed_at == 0
    # The history audit reaches the outdated answer through the closed values.
    old = fc.reachable_with_history(state, "our mutual friend", [author, spouse, citizen])
    assert {"Belgium", "United Kingdom"} <= old


def test_without_supersede_both_values_stay_live():
    ext = fc.extract(FACTS, ScriptedModel(), batch_size=4)
    state = fc.build_state(ext.triples, policy="append-only")
    author = next(p.predicate for p in ext.grammar.patterns.values() if p.label == "author")
    assert len(state.live_on_slot("our mutual friend", author)) == 2
    assert state.op_counts()["supersede"] == 0


def test_run_split_compiles_walks_and_scores():
    question = ("What is the country of citizenship of the spouse of the author of "
                "Our Mutual Friend?")
    model = ScriptedModel({question: {"start": "Our Mutual Friend", "path": [
        "The author of X is Y.", "X is married to Y.", "X is a citizen of Y."]}})
    split = fc.Split("mh_test", tuple(FACTS), (question,), (("Belgium",),), ("q0",))
    out = fc.run_split(split, model)
    assert out["subem"] == 100.0 and out["correct"] == 1
    row = out["predictions"][0]
    assert row["method"] == "walk" and row["prediction"] == "Belgium"
    assert row["relations"] == ["The author of X is Y.", "X is married to Y.",
                                "X is a citizen of Y."]
    assert out["state"]["ops"]["supersede"] == 2


def test_a_miss_on_a_replaced_fact_is_flagged_for_the_errata_audit():
    question = "Who is the author of Our Mutual Friend?"
    model = ScriptedModel({question: {"start": "Our Mutual Friend",
                                      "path": ["The author of X is Y."]}})
    split = fc.Split("sh_test", tuple(FACTS), (question,), (("Charles Dickens",),), ("q0",))
    row = fc.run_split(split, model)["predictions"][0]
    assert row["prediction"] == "Leo Tolstoy" and not row["correct"]
    assert row["gold_follows_replaced_fact"]


def test_start_falls_back_to_a_name_in_the_question():
    question = "Who is the author of Bleak House?"
    model = ScriptedModel({question: {"start": "the Bleak House novel",
                                      "path": ["The author of X is Y."]}})
    split = fc.Split("sh_test", tuple(FACTS), (question,), (("Charles Dickens",),), ("q0",))
    row = fc.run_split(split, model)["predictions"][0]
    assert row["correct"] and row["start"] == "bleak house"


def test_names_match_whole_words_only():
    ext = fc.extract(FACTS, ScriptedModel(), batch_size=4)
    names = fc.Names(fc.build_state(ext.triples))
    assert names.in_question("Who wrote Our Mutual Friend?") == ["our mutual friend"]
    assert names.in_question("Who wrote Our Mutual Friendship?") == []


def test_surface_orientation_needs_no_model_and_ignores_backwards_extractions():
    model = ScriptedModel(invert=("author",), same="B")  # 'same' would be wrong; unused
    ext = fc.extract(FACTS, model, batch_size=4)
    assert ext.orient_calls == 0
    author = next(p for p in ext.grammar.patterns.values() if p.label == "author")
    assert author.order == "SO"
    triple = next(t for t in ext.triples if t.serial == 8)
    assert (triple.subject, triple.object) == ("Our Mutual Friend", "Leo Tolstoy")


def test_model_orientation_fixes_a_relation_the_extractor_reads_backwards():
    model = ScriptedModel(invert=("author",))
    ext = fc.extract(FACTS, model, batch_size=4, orientation="model")
    assert ext.orient_calls == len(ext.grammar.patterns)
    author = next(p for p in ext.grammar.patterns.values() if p.label == "author")
    assert author.orders.most_common(1)[0][0] == "OS"  # every extraction had it backwards
    assert author.order == "SO"  # the pattern-level decision puts it right
    triple = next(t for t in ext.triples if t.serial == 8)
    assert (triple.subject, triple.object) == ("Our Mutual Friend", "Leo Tolstoy")
    state = fc.build_state(ext.triples)
    assert [a.object for a in state.live_on_slot("our mutual friend", author.predicate)] == [
        "Leo Tolstoy"]


def test_quotation_marks_around_a_name_are_dropped():
    raw = json.dumps({"triples": [{"id": 3, "subject": '"Windows Phone"', "relation": "x",
                                   "object": "\u201cMicrosoft\u201d"}]})
    assert fc.parse_extraction(raw) == {3: ("Windows Phone", "x", "Microsoft")}


def test_a_failed_walk_is_repaired_from_the_relations_the_node_has():
    question = "Which country does the spouse of the author of Bleak House hold citizenship of?"
    # The compiled plan's second step names a relation Dickens has no fact for.
    model = ScriptedModel({question: {"start": "Bleak House", "path": [
        "The author of X is Y.", "X was developed by Y.", "X is a citizen of Y."]}})
    model.steps = {"bleak house -> [The author of X is Y.] -> Charles Dickens":
                   "X is married to Y."}
    split = fc.Split("mh_test", tuple(FACTS), (question,), (("United Kingdom",),), ("q0",))
    row = fc.run_split(split, model)["predictions"][0]
    assert row["method"] == "guided" and row["correct"]
    assert row["nodes"] == ["bleak house", "Charles Dickens", "Agatha Christie",
                            "United Kingdom"]


KIND_FACTS = [
    (0, "Basketball was created in the country of Canada."),
    (1, "Hockey was created in the country of Canada."),
    (2, "The capital of Canada is Ottawa."),
    (3, "The capital of France is Paris."),
    (4, "Basketball was created in the country of France."),
    (5, "The name of the current head of the Japan government is Shinzō Abe."),
    (6, "The name of the current head of the Italy government is Giuseppe Conte."),
    (7, "The name of the current head of the France government is Édouard Philippe."),
    (8, "The name of the current head of state in France is Emmanuel Macron."),
    (9, "The name of the current head of state in Canada is Elizabeth II."),
    (10, "The official language of France is French."),
    (11, "The official language of Canada is English."),
]
KIND_TABLE = {"X was created in the country of Y.": "country", "The capital of X is Y.":
              "city or town", "The official language of X is Y.": "language",
              "The name of the current head of the X government is Y.": "person or organization",
              "The name of the current head of state in X is Y.": "person or organization"}


def _kind_split(question: str, gold: str, path: list[str], kind: str) -> tuple:
    model = ScriptedModel({question: {"start": "basketball", "path": path}})
    model.relation_kinds = dict(KIND_TABLE)
    model.question_kinds = {question: kind}
    return model, fc.Split("kind_test", tuple(KIND_FACTS), (question,), ((gold,),), ("q0",))


def test_a_word_every_reading_shares_moves_from_the_slot_into_the_pattern():
    ext = fc.extract(KIND_FACTS, ScriptedModel(), batch_size=4)
    assert ext.patterns_absorbed == 1
    head = next(p for p in ext.grammar.patterns.values() if p.label == "head of government")
    assert head.relation() == "The name of the current head of the X government is Y."
    triple = next(t for t in ext.triples if t.serial == 5)
    assert (triple.subject, triple.object) == ("Japan", "Shinzō Abe")


def test_a_walk_past_the_answer_stops_at_the_step_of_the_wanted_kind():
    question = "Which country was basketball created in?"
    model, split = _kind_split(question, "France", [
        "X was created in the country of Y.", "The capital of X is Y."], "country")
    row = fc.run_split(split, model)["predictions"][0]
    assert row["correct"] and row["prediction"] == "France"
    assert row["repair"] == "stopped" and row["want"] == "country"
    assert model.choices == []  # one repair fits: no choice is asked


def test_a_walk_that_stops_short_goes_on_to_the_wanted_kind():
    question = "What is the capital of the country where basketball was created?"
    model, split = _kind_split(question, "Paris", ["X was created in the country of Y."],
                               "city or town")
    row = fc.run_split(split, model)["predictions"][0]
    assert row["correct"] and row["repair"] == "extended"
    assert row["nodes"] == ["basketball", "France", "Paris"]


def test_when_several_repairs_fit_the_model_chooses_among_them():
    question = "Who heads the government of the country where basketball was created?"
    model, split = _kind_split(question, "Édouard Philippe", [
        "X was created in the country of Y.", "The official language of X is Y."],
        "person or organization")
    model.choose = "Édouard Philippe"
    out = fc.run_split(split, model)
    row = out["predictions"][0]
    assert row["correct"] and row["repair"] == "replaced"
    assert len(model.choices) == 1 and "head of state" in model.choices[0]
    assert "-> French" not in model.choices[0]  # the compiled walk is not offered back


def test_relation_kinds_are_asked_with_values_the_relation_takes():
    question = "Which country was basketball created in?"
    model, split = _kind_split(question, "France", ["X was created in the country of Y."],
                               "country")
    prompts = []
    ask = model.ask

    def spy(messages, **kw):
        prompts.append(messages[-1]["content"])
        return ask(messages, **kw)

    model.ask = spy
    fc.run_split(split, model)
    asked = [u for u in prompts if u.startswith("A knowledge base holds facts of the form")]
    assert asked and "Some of the values Y takes: Canada; France." in asked[0]


def test_without_the_kind_check_the_plan_is_walked_as_compiled():
    question = "Which country was basketball created in?"
    model, split = _kind_split(question, "France", [
        "X was created in the country of Y.", "The capital of X is Y."], "country")
    out = fc.run_split(split, model, kind_check=False)
    assert out["predictions"][0]["prediction"] == "Paris" and out["kind_calls"] == 0

