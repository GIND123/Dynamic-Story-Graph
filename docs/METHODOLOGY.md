# Structured narrative state: what it can and cannot do

A methodology built from what the evidence survived, not from what was hoped
for. Everything below rests on 28 human-annotated novels, 215 public-domain
novels, and 16,200 machine-generated chapters, with no LLM in any metric.

---

## 1. The thesis

> A revision-aware narrative state is a **representational** result, not a
> conditioning signal and not a text-level instrument. It keeps a maintained
> state coherent; it does not help a model write, and its contradiction count
> does not measure a text.

Three claims, each with its scope stated, and three pre-registered negatives
that bound them. The negatives are load-bearing: they are what make the
positive claim narrow enough to be true.

## 2. C1 — The revision calculus (positive, well evidenced)

**Claim.** Given a fixed stream of extracted assertions, an append-only store
turns **0.090–0.422** of its own single-valued slots self-contradictory — at
1.5B, 3B and 7B extractors, over 28 novels — and equipping the store with an
explicit update calculus removes that. Its cost in accuracy is **untested**:
identity and mention scoring never read fact assertions, so the 0.000 is guaranteed by construction, like I1; correct-value scoring in audit phase 4d is the first real test.

**What is measured, and what is not.** The append-only rate is the empirical
quantity. The calculus's own **0.000** is a *conformance check*: invariant I1 is
defined as two live conflicting values in one single-valued slot, and
`_close_and_link` in `dsg/store.py` closes every conflicting assertion before
adding a new one, so I1 = 0 is a postcondition enforced by construction. It
holds on all 184 book-runs, which is what a guarantee looks like rather than
what a measurement looks like. The load-bearing empirical result is the *cost*:
identity CoNLL F1 and mention linking do not move across the revision rung
(intervals spanning zero), against the natural expectation that aggressive
revision discards correct facts.

**Method.** Three update types that append-only pipelines conflate:

| operation | fires when | effect |
| --- | --- | --- |
| `ELABORATE` | later text specifies what earlier text left open | refined in place; nothing retracted |
| `SUPERSEDE` | the **story world** changed | validity interval closed; kept as history |
| `REVISE` | the **reader** was wrong; it was never true | retracted, and so is anything derived from it |

The `SUPERSEDE`/`REVISE` split is the operational form of a narratological
distinction — an event in the story versus a disclosure in the telling — and is
decided by an inspectable lexicon (predicate mutability, evidential source,
revelation markers), never by a model. Seven structural invariants are checked
after every reading step, including prefix causality: no assertion may cite text
the reader has not reached.

**Scope, stated precisely.** This is a claim about *representations given
identical input*, established by holding extraction constant and varying only
the update policy. It is **not** a claim that the resulting state is a faithful
model of the text (see §5).

**Controls.** Every policy replays a byte-identical cached proposal stream, so
differences are attributable to the representation rather than to extractor
variance. Each rung of the ladder adds exactly one mechanism, so each is priced
separately: identity merging, fact revision, deferred commitment, and the cost
of causality against a non-causal oracle.

## 3. C2 — A benchmark needing no annotation and no judge (positive)

**Problem.** Generated stories have no gold. Human judgement is expensive; an
LLM judge is the thing being avoided.

**Method.** Plant the gold. Each premise fixes canon facts drawn from closed
vocabularies whose contradictions are enumerable — eye colour, metal, kinship,
trade, birthplace. A violation is a deterministic test: a contradicting value
bound to the fact's subject (detector v2, `dsg/generate/binding.py`), with a
nearby correction ("not gold but silver") correctly not counted. The published
v1 test, any contradicting word near a mention, was audited against 649 human
labels and replaced (`audit/detector/estimates.md`). Canon is stated in chapter 1 and withheld afterwards, so
the benchmark tests memory rather than prompt-following.

**The metric that makes it trustworthy.** `on_premise` — does the chapter write
about the story it was asked for. Violations are only counted near a mention of
their subject, so a model that stops writing about the premise scores a perfect
violation rate while producing nothing usable. This is not hypothetical: a
fine-tuned writer here scored **0.054** against **0.367** for the base model, an
apparent 7× win, purely by degenerating into pastiche of its training corpus.
`on_premise` exposed it (1.000 against 0.765–0.812, with canon restatement
0.84 against 0.09) and the arm was excluded.

**Why this is the durable contribution.** It is gold by construction, so unlike
§5 it does not depend on extraction quality at all.

## 4. C3 — State conditioning did not help generation in this setup (negative; draft)

Five designs, four runs, 30 stories, paired within story (counts in
`docs/GENERATION_FINDINGS.md`). Every number here is scored with detector v2,
which counts a value only when it is bound to its holder; the published v1
detector's flags were real about one time in eight (§3,
`audit/detector/estimates.md`). The v1 table is kept in
`docs/GENERATION_FINDINGS.md` §1–6.

> **Draft wording.** Scope: Qwen2.5-3B writer, state supplied as a digest or
> retrieved slice, about 10K words, deterministic test on planted canon. Holm
> correction over the same 27 comparisons, per detector version
> (`audit/generation/holm_v2.json`).

| memory | violations ↓ (v2) | v1 | tokens | verdict |
| --- | --- | --- | --- | --- |
| none | 0.271 | 0.487 | 112 | floor |
| previous chapter | 0.050 | 0.312 | 1,017 | strong, cheap |
| full transcript | 0.029 | 0.254 | 5,362 | memory baseline, 5× the context |
| serialised state digest | 0.246 | 0.588 | 357 | ties no memory (−0.050, ns); loses to the full transcript (+0.204, sig.) |
| digest + previous chapter | 0.037 | 0.379 | 1,194 | ties previous alone (+0.008, ns) |
| beat-conditioned retrieval | 0.304 | 0.571 | 212 | ties no memory (+0.033, ns) |
| retrieval + previous chapter | 0.042 | 0.317 | 1,098 | ties previous alone |
| + graph guard | 0.042 | 0.317 | 1,095 | no effect |

Under v2 neither graph design is worse than no memory; the v1 "harm" came from
the detector charging other characters' descriptions to the subject. Neither is
better either. Recent prose does the work: arms with the previous chapter
violate 0.03–0.05 of the canon, arms without it 0.23–0.30. A rolling summary
beats the digest by 0.121 (adjusted p 0.001).

**The state did not hold the canon.** It held **0.492** of the planted canon at
the moment of writing, and in the state-only arm the calculus followed the
drifting prose, from 4.0 of 8 facts at chapter 1 to 2.7 at chapter 20. A reader's
calculus treats every fact as revisable; a writer's canon is not. The `canon-*`
arms seed the graph with the planted canon as `AUTHORED` facts that nothing read
back from generated text can close. Their 8-story laptop pilot
(`docs/GENERATION_FINDINGS.md` §0.1) found the seeded state held all of the canon
but the writer still broke 5 of 64 facts, against 8 read back and 1 for the
previous chapter; nothing there is significant.

**It does not replicate a published negative.** The Narrative World Model's State
Memory condition (0.358 against 0.898 for query-conditioned retrieval) is a
question-answering condition, not generation; it still beats RAG and GraphRAG,
and the authors trace most of its misses to their evidence budget truncating the
serialised store. It is a related design, not a replication.

## 5. C4 — The contradiction count does not measure a text (negative, and it
constrains C1)

We tested our own instrument's external validity and it failed. That test is
reported because it bounds what C1 may claim.

**Design.** 215 published novels and 30 generated stories, first 20 chapters
each, read with the *same* extraction prompt, reconciler and policy. If the
contradiction rate measures textual consistency, professionally edited novels
should score far below machine-generated ones.

**Result.** They do not separate: AUC **0.394**, 95% CI [0.259, 0.534] — the
interval spans chance. Published novels score **0.238**, which is not credible
as a rate of genuine self-contradiction in edited prose. *(Computed at commit
`0be8e0d`; this predates the current-code rerun of the reading study and was not
recomputed.)*

**Diagnosis.** The flagged "contradictions" in real novels are extraction
artefacts. In *Peter Pan*: `Mrs. Darling.occupation: [wife, mother]` — both
true; `Nana.material: [Newfoundland dog, dog]` — the same thing at different
precision; `Wendy.resides_in: [14, nursery]` — a house number and a room.

**Correction applied.** `occupation` is genuinely multi-valued and was
reclassified; refinement detection was broadened so a more precise restatement
is not counted as a rival value. This lowered both populations (human
0.267→0.238) and still did not separate them. **Residual extraction noise
dominates the absolute level.**

**What this licenses and forbids.** C1 stands: it is a controlled comparison of
policies on identical input, and that comparison is unaffected by a shared noise
floor. What is *forbidden* is reporting the contradiction rate as a measure of
how consistent a text is. We do not.

## 6. Design principles worth stating

1. **Hold extraction constant.** Every policy comparison replays a
   byte-identical cached stream, so representation and extractor never confound.
2. **Gold by construction beats gold by judgement, but the test still needs
   auditing.** The planted canon needs no annotation and no model. The string
   test that reads it did: a 649-row human audit found v1's flags real one time
   in eight, and the bias fell hardest on the graph arms.
3. **Every headline metric needs a denominator that can expose its artefact.**
   `on_premise` for violation rate; the human-vs-machine test for the
   contradiction rate. One caught a 7× false positive; the other invalidated a
   claim we wanted to make.
4. **Pre-register the falsifiers.** Four reading-study falsifiers were committed
   before any result; three fired, and are reported as such. The generation
   falsifiers came after the first two generation runs, so generation gaps are
   reported with Holm correction (draft).
5. **Price causality.** A non-causal oracle given the same extraction bounds
   what reading forward costs, separately from what the method buys.

## 7. Honest positioning

This is a paper about the limits of a popular idea, with one solid positive
result and a reusable benchmark. It is not a system paper claiming better story
generation, because the evidence does not support one.

The field is actively building state-conditioned writers. Evidence with
intervals that four such designs fail — plus a metric that catches the
degenerate-model artefact which makes them look like they work, plus a
demonstration that the obvious consistency metric measures its own extractor —
is a contribution of the kind that saves other people months.

## 8. What would extend it

1. **Mention-level identity gold** (BookCoref) to replace the alias-set proxy.
2. **Validate the `SUPERSEDE`/`REVISE` decision itself.** Done at audit scale:
   250 labelled conflict pairs (`audit/calculus/estimates.md`, provisional until
   adjudication). The applied operation matches the human label on 0.24 of
   clashes; keeping the new value is right on 0.99 of the real ones. A few
   hundred more pairs, adjudicated, would settle the `REVISE` rules.
3. **A second model family**, to show the negatives are not Qwen-specific.
4. **Human validation of the planted-canon metric.** Done: 649 labelled rows,
   v1 replaced by v2 (§3).
