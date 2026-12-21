# DSG: Dynamic Story Graph

A revision aware narrative state for book length fiction, and a study of what
such a state is actually good for.

Every number on this page comes from a generated report under
`artifacts/report/`. Nothing is typed by hand. No large language model appears
in any metric.

```bash
python -m dsg doctor                  # environment and corpus check
python -m pytest tests/dsg -q         # 158 tests, no weights, no network
```

## Contents

1. [What this is](#1-what-this-is)
2. [The revision calculus](#2-the-revision-calculus)
3. [Result one: maintaining a state](#3-result-one-maintaining-a-state)
4. [Result two: writing with a state](#4-result-two-writing-with-a-state)
5. [Result three: measuring a text](#5-result-three-measuring-a-text)
6. [The benchmark](#6-the-benchmark)
7. [Architecture](#7-architecture)
8. [Reproducing](#8-reproducing)
9. [Artifacts](#9-artifacts)
10. [Limitations](#10-limitations)

## 1. What this is

A reader builds a model of a novel as the novel arrives. At any point they know
only what they have been told. Fiction is written for that constraint and
exploits it: identity is withheld and later disclosed, beliefs are planted and
later corrected, and the world changes while what was true earlier stays true of
its moment.

Automatic narrative extraction usually ignores the constraint and reads the
finished text with full access to the ending. This project builds the state
forward instead, under a strict prefix causal rule, and then asks three
questions.

| question | answer | evidence |
|---|---|---|
| Can a maintained state stay coherent as a book proceeds? | Yes, and the update rules are what make it so | 28 novels, 3 extractor sizes |
| Does that state help a model write a long story? | No, in five separate designs | 18,600 generated chapters |
| Does its contradiction count measure how consistent a text is? | No, it measures the extractor | 215 novels vs 30 stories |

The second and third answers are negative. They are reported because they bound
what the first answer may claim.

## 2. The revision calculus

Three update types that append only pipelines conflate.

| operation | fires when | effect on the earlier belief |
|---|---|---|
| `ELABORATE` | later text specifies what earlier text left open | refined in place, nothing retracted |
| `SUPERSEDE` | the story world changed | validity interval closed, kept as history |
| `REVISE` | the reader was wrong, it was never true | retracted, and so is anything derived from it |

The split between `SUPERSEDE` and `REVISE` is the operational form of a
narratological distinction, an event in the story versus a disclosure in the
telling. It is decided by an inspectable table in `dsg/lexicon.py`, covering
predicate mutability, evidential source and surface revelation markers. A
language model never makes that call.

Each assertion carries two clocks. Discourse time records while the reader held
the belief. Story time records while the fact held in the world. Story time is represented but is currently set from reading position (`valid_from` = `d_open` = the window index, and `valid_to` is set on close the same way), so the two clocks do not yet differ; the difference between a plot event and a reveal is carried by the operation (`SUPERSEDE` vs `REVISE`), not by the clocks.

Seven structural invariants are checked after every reading step, including
prefix causality: no assertion may cite text the reader has not reached.

## 3. Result one: maintaining a state

Given a fixed stream of extracted assertions, an append only store turns a large
share of its own slots self contradictory. A store with the full calculus reports
none.

| corpus and extractor | documents | append only | DSG |
|---|---|---|---|
| PDNC, Qwen2.5 7B | 28 novels | **0.382** | 0.000 |
| PDNC, Qwen2.5 3B | 28 novels | **0.422** | 0.000 |
| PDNC, Qwen2.5 1.5B | 28 novels | **0.090** | 0.000 |
| LitBank, Qwen2.5 7B | 100 excerpts | **0.185** | 0.000 |

Share of single valued slots holding two or more live conflicting values. Lower
is better. Numbers are recomputed under current code (after commit `0be8e0d`);
`audit/repro/study_current_code.md` lists published vs current values.

**The empirical column is the left one.** Invariant I1 is defined as two live
conflicting values in one single valued slot, and `_close_and_link` in
`dsg/store.py` closes every conflicting assertion before adding a new one, so
I1 = 0 is a postcondition the calculus enforces by construction. It holds on all
184 book runs, which is what a guarantee looks like rather than what a
measurement looks like. The 0.000 column is a conformance check and is reported
as one.

The accuracy metrics do not move across the revision rung, but that is
guaranteed rather than measured: identity and mention scoring never read fact
assertions. Whether aggressive revision discards correct facts is untested; the
first real test is correct-value scoring in audit phase 4d.

Each rung of the policy ladder adds exactly one mechanism, so each is priced on
its own. Every policy replays a byte identical cached proposal stream, so
differences are attributable to the representation and never to extractor
variance.

![Mechanism ladder](../docs/figures/fig1-ladder-pdnc7b.png)

Reading the panels: persistent state buys a large amount of accuracy and at the
same time introduces contradiction. Fact revision removes that contradiction on
every book; its accuracy cost is untested. Deferred commitment converts rollbacks into
monotone updates. Grey means the interval crosses zero.

![Reading results](../docs/figures/fig2-reading-main.png)

The effect holds across extractor sizes.

![Model scale](../docs/figures/fig5-model-scale.png)

**Scope.** This is a claim about representations given identical input. It is
established by holding extraction constant and varying only the update policy.
It is not a claim that the resulting state is a faithful model of the text. See
section 5.

**What identity accuracy does not show.** A pre registered falsifier fired here.
The calculus does not improve identity accuracy at any model size, for example
CoNLL F1 of 0.659 against 0.664 at 7B. What it buys is consistency, not
accuracy, and the write up says so.

## 4. Result two: writing with a state

Five ways of using the graph at generation time, four runs, 18,600 chapters,
30 stories, conditions paired within story.

Five ways of using the graph at generation time were tested. None helps. Every
number below is scored with detector v2, which counts a value only when it is
bound to its holder. The published v1 detector's flags were real about one time
in eight in a 649-row human audit (`audit/detector/estimates.md`); its numbers
are kept in the v1 column and in `docs/GENERATION_FINDINGS.md` §1–6.

| use of the graph | violations (v2) | v1 | prompt tokens | verdict |
|---|---|---|---|---|
| none, no memory at all | 0.271 | 0.487 | 112 | floor |
| previous chapter, no graph | 0.029 to 0.050 | 0.312 to 0.354 | 1,017 | memory baseline |
| full transcript, no graph | 0.021 to 0.042 | 0.254 to 0.400 | 5,362 | memory baseline |
| carried: serialised state digest | 0.246 | 0.588 | 357 | ties no memory |
| carried plus recent text | 0.037 | 0.379 | 1,194 | ties recent text alone |
| queried: beat conditioned retrieval | 0.304 | 0.571 | 212 | ties no memory |
| queried plus recent text | 0.042 | 0.317 | 1,098 | ties recent text alone |
| used to rank four candidates | 0.025 | 0.300 | 1,017 | ties choosing blind (0.042) |

Paired bootstrap over stories within each run, 100,000 resamples, 95 percent
intervals, Holm correction over the 27 violation-rate comparisons within each
detector version (`audit/generation/holm_v2.json`, family fixed in
`audit/ANALYSIS_PLAN.md`).

| comparison | v2 difference | raw interval | Holm-adjusted p | v1 difference |
|---|---|---|---|---|
| serialised digest minus none (hybrid run) | −0.050 | [−0.108, +0.008] | 1.000 | +0.083 |
| serialised digest minus none (run 1) | −0.029 | [−0.096, +0.038] | 1.000 | +0.075 |
| digest plus previous minus previous alone | +0.008 | [−0.013, +0.029] | 1.000 | +0.071 |
| beat retrieval minus none | +0.033 | [−0.042, +0.108] | 1.000 | +0.083 |
| retrieval plus previous minus previous alone | −0.008 | [−0.038, +0.021] | 1.000 | +0.004 |
| guard minus no guard | +0.000 | [−0.017, +0.017] | 1.000 | +0.000 |
| digest minus full transcript (hybrid run) | +0.204 | [+0.158, +0.246] | 0.001 | |
| digest minus rolling summary (run 1) | +0.121 | [+0.067, +0.179] | 0.001 | |
| **graph ranking minus choosing blind** | −0.017 | [−0.038, +0.000] | 1.000 | +0.004 |

Under v1 the digest and beat retrieval looked worse than no memory. That was the
detector: a digest makes the writer describe every character, and v1 charged
other characters' eyes and hair to the subject. Under v2 neither graph design is
worse than no memory, and neither is better. Recent prose does the work. The
last row is the one the project's own negatives predicted should succeed:
ranking candidates for one chapter position is the relative case, where
extractor noise should cancel. It still does not work, and the blind arm is what
shows it.

![Canon violation over chapters, detector v2, retrieval run](../docs/figures/fig3-canon-violation.png)

![Generation summary, detector v2, retrieval run](../docs/figures/fig4-generation-final.png)

Three things follow.

**The state did not hold the canon.** It held 0.492 of the planted canon at the
moment of writing, and in the state-only arm the calculus followed the drifting
prose, from 4.0 of 8 facts at chapter 1 to 2.7 at chapter 20. A reader's
calculus treats every fact as revisable; a writer's canon is not. The `canon-*`
arms seed the graph with the planted canon as `AUTHORED` facts that nothing read
back from generated text can close (`PolicyConfig.protect_authored`). In an
8-story laptop pilot the seeded state held all of the canon, yet the writer still
broke 5 of 64 planted facts, against 8 for the read-back state and 1 for the
previous chapter alone; no difference is significant at that size
(`docs/GENERATION_FINDINGS.md` §0.1).

**It does not replicate a published negative.** The Narrative World Model's
State Memory condition (0.358 against 0.898 for query conditioned retrieval) is a
question-answering condition, not generation; it still beats RAG and GraphRAG,
and the authors trace most of its misses to their evidence budget truncating the
serialised store. It is a related design, not a replication.

**The baselines are stable once the detector is fixed.** Under v1 the full
transcript moved from 0.254 to 0.400 across three runs, a spread of 0.146, and
this section once concluded that conditions whose prompt grows without bound need
several seeds. Under v2 the same runs score 0.029 to 0.042 (spread 0.013): the
instability was the detector's. Both memory baselines beat no memory in every
run, and their ordering against each other is within 0.02.

### A false positive caught

Run one also included a LoRA fine tuned on 6,876 state conditioned examples. It
scored 0.054 against 0.367 for the base model, an apparent seven fold win. It
was not real. The model had degenerated into pastiche of its training corpus,
reproducing even the hard wrap indentation of Project Gutenberg, and a model
that stops writing about the premise cannot violate its canon.

| | base conditions | tuned conditions |
|---|---|---|
| chapters mentioning any premise character | 1.000 | 0.765 to 0.812 |
| canon facts actively restated | 0.838 to 0.887 | 0.092 to 0.163 |

`on_premise` is now a first class metric so this cannot be reported as a win
again. The tuned arm is excluded from every conclusion.

## 5. Result three: measuring a text

We tested the instrument's external validity and it failed. The test is reported
because it constrains section 3.

**Design.** 215 published novels and 30 generated stories, first 20 chapters
each, read with the same extraction prompt, the same reconciler and the same
policy. If the contradiction rate measures textual consistency, professionally
edited novels should score far below machine generated ones.

| population | documents | mean rate | median |
|---|---|---|---|
| published novels | 215 | 0.238 | 0.236 |
| generated stories | 30 | 0.212 | 0.167 |

**AUC 0.394, 95 percent interval [0.259, 0.534].** The interval spans chance.
Published novels score 0.238, which is not a credible rate of genuine self
contradiction in edited prose. *(Computed at commit `0be8e0d`; this predates the
current-code rerun of section 3 and was not recomputed.)*

**Diagnosis.** The flagged conflicts in real novels are extraction artefacts. In
Peter Pan: `Mrs. Darling.occupation: [wife, mother]`, both true;
`Nana.material: [Newfoundland dog, dog]`, one thing at two precisions;
`Wendy.resides_in: [14, nursery]`, a house number and a room.

**Correction applied.** `occupation` is genuinely multi valued and was
reclassified. Refinement detection was broadened so a more precise restatement
is not treated as a rival value. Both populations dropped, human from 0.267 to
0.238, and they still did not separate. Residual extraction noise dominates the
absolute level.

**What this licenses.** Section 3 stands, because it compares policies on
identical input and a shared noise floor cancels. What is forbidden is reporting
the contradiction rate as a measure of how consistent a text is, and we do not.

## 6. The benchmark

Generated stories have no gold. Human judgement is expensive and a language
model judge is the thing being avoided. So the gold is planted.

Each premise fixes canon facts drawn from closed vocabularies whose
contradictions are enumerable: eye colour, metal, kinship, trade, birthplace. A
violation is a deterministic test: a contradicting value bound to the fact's
subject (detector v2, `dsg/generate/binding.py`). A nearby correction, for example
"not gold but silver", is correctly not counted. The first version, any
contradicting word near a mention, was audited against human labels and replaced
(`audit/detector/estimates.md`).

Canon is stated in chapter 1 and withheld from chapter 2 onward, so the
benchmark tests memory rather than prompt following.

Two properties make it durable. It is gold by construction, so unlike section 5
it does not depend on extraction quality at all. And it ships with
`on_premise`, the denominator that exposes the degenerate model artefact above.

The revision trace also yields a descriptive view of where a reader's model is
refined against where it is corrected.

![Elaboration and revision trends against reading position, narrative and shuffled order, Spearman rho at 3B and 7B](../docs/figures/fig6-revision-profile.png)

Reported with a shuffled window control, because state growth alone manufactures
such trends. Elaboration declines with reading position at both 3B (ρ −0.850)
and 7B (ρ −0.741), and under shuffling it is flat (3B −0.141, p 0.55; 7B +0.292,
p 0.21), so it is a property of narrative order. This measure excludes the
low-confidence overwrite rule (`elaborate:provisional`), so it differs from the
one published earlier; the earlier reading, real at 3B and reversing at 7B, came
from counting that rule as elaboration *(Draft, pending audit phase 4c: in the measure that counts the rule, at 3B, 278 of the 972 operations counted in the elaboration rate (28.6%) are low-confidence `ELABORATE` overwrites; 1,263 of 2,708 (46.6%) at 7B (`audit/calculus/elaborate_census.json`). Whether the remaining `ELABORATE` operations are refinements depends on the 4c labels.)*. Most of the revision trend survives shuffling, so it is
largely an artefact of the state getting larger.

## 7. Architecture

```
                 prefix causal boundary: at step t the system may read
                 window t and state from windows before t, nothing later

  text ──> windows ──> LLM PROPOSES ──> RECONCILER DISPOSES ──> STATE
              ^         typed lines      classify, resolve        entities
              |         never writes     apply the calculus       assertions
              |                          check 7 invariants       revision log
              └───────── next window ────────────┘
```

The language model has no write access. It emits proposals; a deterministic
reconciler classifies each one, resolves identity, applies the calculus and
enforces the invariants. Two consequences matter: the reasoning under test is
not a black box, and extraction can be cached and replayed so every policy sees
a byte identical stream.

| module | responsibility |
|---|---|
| `schemas.py` | assertions with two clocks, discourse time and story time (story time currently set from reading position) |
| `lexicon.py` | predicate mutability, revelation markers, closed ranges |
| `matching.py` | conservative surface matching, title aware |
| `store.py` | the calculus, the policy ladder, the revision log |
| `invariants.py` | seven structural checks plus the bounded slot rate |
| `proposals.py` | prompt, tolerant line parser, policy free digest |
| `policies/runner.py` | replays one cached stream under any policy |
| `generate/` | planted canon, memory conditions, the graph guard |
| `eval/` | identity, mention probes, speaker, process, discrimination |
| `infra/` | Modal apps for extraction, dataset building, training, generation |

**Title aware matching.** In this corpus "Mr. Bennet", "Mrs. Bennet" and "Miss
Bennet" are three people who share a surname. Comparing surfaces with the
honorific stripped collapsed a household into one node, and 74 gold characters
in Pride and Prejudice into three. Titles are now distinguishing.

**The merge constraint.** An identity link may bind an unnamed reference to a
named character, or link two surface compatible names. It may not assert that
two separately named characters are one person, because a single bad link fuses
two people and the fused node then attracts more. This was adopted after
measurement: across 205 links on one novel, repetition did not separate good
from bad, since `Mr. Darcy -> Elizabeth` was proposed nine times, as often as
the correct `Mr. Bingley -> Bingley`.

## 8. Reproducing

The GPU stage runs once per corpus and model. Everything downstream is
deterministic CPU work over cached proposals, so the whole study re scores for
free after a change to the calculus.

```bash
# reading study
modal run dsg/infra/modal_extract.py::main --corpus pdnc --model qwen7b
python -m dsg study  --corpus pdnc --proposals artifacts/proposals/pdnc-qwen7b-w3200 \
                     --out artifacts/results/pdnc-qwen7b
python -m dsg report --results artifacts/results/pdnc-qwen7b --out artifacts/report/pdnc-qwen7b

# generation study
scripts/run_pipeline.sh                 # dataset, LoRA, generation, report
STAGE=generate scripts/run_pipeline.sh  # one stage

# operating on an unreliable connection
scripts/modal_control.sh status | stop | fetch
```

Jobs are deliberately not detached. Losing the client kills the container, which
stops the billing. That is only safe because every stage checkpoints as it goes,
the dataset build every two chapters, the trainer every 50 steps, generation
after every chapter, and re running the same run id resumes. `scripts/supervise.sh`
waits for the network to return and retries, so progress accumulates across
drops.

`--backend mock` runs the entire pipeline with no weights and no network, which
is what continuous integration exercises.

## 9. Artifacts

| artifact | location |
|---|---|
| training dataset, 6,876 examples from 215 novels | `GOVINDFROM/dsg-state-continuation` |
| LoRA adapter, validation loss 2.7182 to 2.5439 | `GOVINDFROM/dsg-writer-qwen3b` |
| results, figures, raw generations, extraction proposals | `GOVINDFROM/dsg-artifacts` |

Corpora are fetched from source and never redistributed here.

| corpus | supplies | source |
|---|---|---|
| PDNC, 28 novels | full text, gold alias sets, 37,131 gold quotations with speakers | Priya22/project-dialogism-novel-corpus |
| LitBank, 100 excerpts | gold coreference, short context control | dbamman/litbank |
| Project Gutenberg, 215 novels | training corpus for the writer | sedthh/gutenberg_english |

## 10. Limitations

**Extraction is the binding constraint everywhere.** Capture by canon type at
chapter 20: eye colour 0.50, trade 0.38, hair 0.33, birthplace 0.23, object
material 0.12. The extractor is character centric and largely ignores objects.

**Identity gold is alias level.** PDNC alias sets are surface strings, not full
mention level coreference. The mention linking probe partly compensates but
covers only referring expressions inside quotations.

**We are not competitive with supervised coreference and do not claim to be.**
That line reaches roughly 81 CoNLL F1 on LitBank with supervised systems scored
on mention clusters. Our identity plane is unsupervised and scored on a
different item set. The numbers are not comparable.

**The generation premises are synthetic.** That is the price of controlled gold.
The method transfers to any premise with checkable attributes.

**One model family.** Everything is Qwen2.5. A second family would establish
that the negatives are not family specific.

**The `SUPERSEDE` versus `REVISE` decision is itself unevaluated.** It is the
conceptual centre and the least tested part. A few hundred hand annotated
conflict pairs would settle it.

**Nicknames are unrecoverable** under the merge constraint. "Lizzy" and
"Elizabeth" share no surface material, so the guard that correctly blocks
"Jane to Elizabeth" also blocks the correct "Lizzy to Elizabeth".
