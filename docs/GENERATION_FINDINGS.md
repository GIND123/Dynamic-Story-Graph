# Generation findings

Four runs, 18,600 generated chapters, 30 stories, conditions paired within
story. Canon is planted in chapter 1 and withheld afterwards. Violations are
deterministic string tests against the planted canon; no language model appears
in any metric.

## 0. Detector v2 rescoring (supersedes the v1 numbers below)

The published violation test (v1) flags any other vocabulary value within 220
characters of a mention of the subject. Against the audit's human labels, its
flags were real continuity errors about one time in eight: stratum-weighted
precision 0.124 [0.068, 0.198] on the held-out half
(`audit/detector/estimates.md`). Detector v2 (`dsg/generate/binding.py`) counts a
value only when it is bound to its holder. On the same held-out half it has
precision 0.741 [0.481, 0.981] and recall 0.743 [0.527, 0.922]; its rules were
written from the dev half alone. Both figures stay provisional until the four
pending overlap disagreements are adjudicated.

Every run was rescored from its saved chapters, with no regeneration
(`python -m dsg.eval.multiplicity --detector v2`, `audit/generation/holm_v2.json`;
same 27 comparisons, same Holm family, the two versions never pooled).

| gap (within run) | v1 Δ | v2 Δ | v2 raw 95% CI | v2 Holm p |
|---|---|---|---|---|
| digest − no memory (hybrid run) | +0.083 | −0.050 | [−0.108, +0.008] | 1.0 |
| digest − no memory (run 1) | +0.075 | −0.029 | [−0.096, +0.038] | 1.0 |
| beat retrieval − no memory | +0.083 | +0.033 | [−0.042, +0.108] | 1.0 |
| digest + previous chapter − previous chapter | +0.071 | +0.008 | [−0.013, +0.029] | 1.0 |
| digest − full transcript (hybrid run) | | +0.204 | [+0.158, +0.246] | 0.001 |
| digest − rolling summary (run 1) | | +0.121 | [+0.067, +0.179] | 0.001 |
| rolling summary − no memory (run 1) | | −0.150 | [−0.200, −0.096] | 0.001 |
| graph ranked − blind choice | +0.004 | −0.017 | [−0.038, 0.000] | 1.0 |

What changes:

1. **The state is not worse than no memory.** Both "significant harm" readings in
   the v1 draft came from the detector: a digest makes the writer describe every
   character, and v1 then reads other characters' eyes and hair beside the
   subject's name as violations. Under v1 the flags in the digest arm were real
   about 0.04 of the time (`audit/detector/estimates.md`, by condition).
2. **The state is not better than no memory either, and it loses to a rolling
   summary.** A summary the 3B writer keeps for itself beats the 3B extractor's
   state digest by 0.121.
3. **Recent prose does the work.** Every arm that carries the previous chapter
   violates 0.03 to 0.05 of the planted canon, and every arm without it 0.23 to
   0.30. Nothing added on top of the previous chapter (digest, retrieved slice,
   graph guard, graph ranking) moves it.
4. **The run-to-run instability in §3 was the detector's.** Under v2 the full
   transcript scores 0.042, 0.029 and 0.033 in runs 2 to 4 (spread 0.013, against
   0.146 under v1); the previous chapter 0.029, 0.050, 0.037; no memory 0.296,
   0.271. The benchmark is stable across seeds once the detector reads bindings.

**Why the state did not help: it never held the canon.** The state is read back
out of chapter 1 by the 3B extractor. When it was used for writing it held 0.492
of the planted canon, and in the state-only arm the calculus then followed the
prose as it drifted, from 4.0 of 8 facts at chapter 1 to 2.7 at chapter 20. The
reader's calculus treats every fact as a belief that later text may revise; a
writer's canon is not a belief. The `canon-*` arms (`dsg/generate/conditions.py`)
seed the graph with the planted canon as `AUTHORED` facts, which nothing read
back from generated text can close (`PolicyConfig.protect_authored`).

### 0.1 Laptop pilot of the seeded canon (pilot, not a result)

8 stories × 8 chapters of about 500 words, Qwen2.5-3B-Instruct at 4 bits through
Ollama on an 8 GB laptop GPU, scored by detector v2. A 4-bit local model is not
the bf16 model of the published runs, so the pilot is compared only within
itself. The comparisons, the family and the test were fixed in
`dsg/eval/pilot.py` and committed while it ran, before any chapter was scored; the summary is
`audit/generation/local_canon_pilot.{json,md}`.

| arm | facts broken (of 64) | violation rate | canon in state | restated | prompt tokens |
|---|---|---|---|---|---|
| previous chapter | 1 | 0.016 | — | 0.406 | 1,031 |
| full transcript | 5 | 0.078 | — | 0.391 | 4,781 |
| state (read back) | 8 | 0.125 | 0.266 | 0.391 | 365 |
| state + previous chapter | 8 | 0.125 | 0.297 | 0.375 | 1,164 |
| seeded state | 5 | 0.078 | 1.000 | 0.688 | 366 |
| seeded state + previous chapter | 5 | 0.078 | 1.000 | 0.484 | 1,269 |
| same, with repair | 6 | 0.094 | 1.000 | 0.516 | 1,278 |

| comparison (violation rate) | Δ | sign-flip p | Holm p | stories a / b better |
|---|---|---|---|---|
| **seeded state − state** (primary) | −0.047 | 0.594 | 1.000 | 5 / 2 |
| seeded state − previous chapter | +0.062 | 0.250 | 1.000 | 0 / 3 |
| seeded + previous − state + previous | −0.047 | 0.531 | 1.000 | 4 / 2 |
| seeded + previous − previous chapter | +0.062 | 0.500 | 1.000 | 0 / 2 |
| seeded + previous − full transcript | +0.000 | 1.000 | 1.000 | 4 / 2 |
| repair − no repair | +0.016 | 1.000 | 1.000 | 1 / 2 |

What it shows, and what it cannot:

1. **Seeding fixes the state, not the writer.** The seeded arms hold every
   planted fact at every chapter; the read-back state holds 0.27–0.30. The
   writer still breaks 5 of 64 facts with the canon in its prompt, against 8
   without. The direction favours seeding, in 5 of the 7 stories where the arms
   differ, but nothing is significant.
2. **The previous chapter is still the arm to beat.** It broke 1 fact of 64. No
   arm with a state did better, and no story favoured a seeded arm over it.
3. **The seeded writer restates the canon more** (0.688 of facts against
   0.391), so it has more chances to get one wrong. A per-mention rate was not in
   the fixed family and is not tested here.
4. **Repair did not help.** It fired 9 times and cleared the clash on
   re-extraction 4 times; the repaired arm broke one fact more.
5. **The pilot cannot settle any of this.** With 8 stories the smallest exact
   two-sided p is 2/256; Holm over six raises it to 0.047, so only a comparison
   on which every story agreed could pass. The counts are small (1 to 8 broken
   facts an arm). Eight chapters is also short enough for the previous chapter to
   carry most of the canon, which is the regime the state was never meant to win.
   The follow-up, 16 stories × 20 chapters on the laptop, puts the seeded graph
   against the writer's own rolling summary, where a compact memory can be told
   apart. Its plan and falsifier were fixed before the run (`docs/METHODOLOGY_V2.md`
   §3.1), and that section explains why the 60-chapter E2 was withdrawn.

Sections 1 to 6 below are the v1 record, kept as it was published. Read their
numbers as v1 and their conclusions through the table above.

## 1. What was tried

| use of the graph | design | outcome |
|---|---|---|
| carried as context | serialised state digest in the prompt | worse before correction; not significant after correction |
| carried plus recent text | digest and the previous chapter | worse before correction; not significant after correction (vs the previous chapter alone, +0.071) |
| queried by the next beat | retrieve only what the beat implicates | worse than no memory, significant after correction |
| queried plus recent text | retrieval and the previous chapter | ties the previous chapter alone |
| used to rank candidates | draw four, pick the most consistent | indistinguishable from picking blind |

## 2. The ranking result, and why the control mattered

Ranking was motivated by the finding in `METHODOLOGY.md` section 5 that absolute
contradiction counts are dominated by extraction noise while relative
comparisons on identical input are sound. Ranking four candidates for the same
chapter position is the relative case, so the noise should cancel in the
ordering.

| condition | violations | prompt tokens |
|---|---|---|
| previous chapter, one sample | 0.354 | 1,005 |
| previous chapter, four samples chosen blind | 0.296 | 1,012 |
| previous chapter, four samples ranked by the graph | 0.300 | 1,017 |
| full transcript, one sample | 0.400 | 5,360 |

| comparison | difference | interval | excludes zero |
|---|---|---|---|
| graph ranked minus one sample | -0.054 | [-0.129, +0.025] | no |
| blind choice minus one sample | -0.058 | [-0.142, +0.025] | no |
| **graph ranked minus blind choice** | **+0.004** | [-0.058, +0.063] | **no** |

The graph adds nothing over choosing blind from the same four candidates. Any
apparent gain belongs to the extra sampling, and even that does not clear the
interval.

Without the blind arm this would have been reported as a reduction of 0.054
from graph ranking. The control is what separates a mechanism from a budget.

## 3. A correction, and a limit of the benchmark

Earlier notes in this project stated that the previous chapter beats the full
transcript, and separately that the full transcript is best. Both were read from
single runs and neither is safe.

| condition | run 2 | run 3 | run 4 | spread |
|---|---|---|---|---|
| no memory | 0.504 | 0.487 | not run | 0.017 |
| previous chapter | 0.308 | 0.312 | 0.354 | 0.046 |
| **full transcript** | 0.329 | 0.254 | 0.400 | **0.146** |

The full transcript condition moves by 0.146 across runs, which is larger than
almost every effect discussed in this project. Its ordering against the previous
chapter is therefore **not established**, and the honest statement is that both
beat no memory while their ranking against each other is unresolved at this
sample size.

What survives the variance is the part that is large and repeated: in each run
in the table above, no memory is worse than both memory baselines, and every
graph conditioning design lands at or below the memory baselines rather than
above them. No memory is not the worst condition overall: the digest and beat
retrieval score above it (worse), and in run 1 the rolling summary ties it
(−0.008).

**Implication for the benchmark.** Conditions whose prompt grows without bound
are unstable across seeds. Effects below roughly 0.15 on such conditions need
several seeds before they are reported. Within run paired comparisons remain
valid, because premises and sampling seeds are shared; cross run comparisons of
a single condition are not.

## 4. The false positive caught in run 1

Run 1 included a LoRA fine tuned on 6,876 state conditioned examples. It scored
0.054 against 0.367 for the base model, an apparent sevenfold win. It was not
real: the model had degenerated into pastiche of its training corpus,
reproducing even the hard wrap indentation of Project Gutenberg, and a model
that stops writing about the premise cannot violate its canon.

| | base conditions | tuned conditions |
|---|---|---|
| chapters mentioning any premise character | 1.000 | 0.765 to 0.812 |
| canon facts actively restated | 0.838 to 0.887 | 0.092 to 0.163 |

`on_premise` is now a first class metric. The tuned arm is excluded from every
conclusion.

## 5. Why the conditioning line is closed

> **v1 record.** Superseded by §0 (detector v2).

Five designs, four runs, 18,600 chapters. Four falsifiers were stated before the
retrieval and selection runs, but after the first two runs (§6).
Three separate controls each removed an apparent effect: `on_premise` removed a
sevenfold win, the blind selection arm removed a 0.054 gain, and the cross run
spread removed a baseline ordering.

The state held 0.492 of the planted canon at the moment of writing and
conditioning on it still added nothing, so this is not an extraction ceiling.
The digest result resembles, but does not replicate, the Narrative World Model's
State Memory condition: that is a question-answering condition, it beats RAG and
GraphRAG, and its authors trace most of its misses to their evidence budget
truncating the serialised store.

The reading result in `METHODOLOGY.md` section 2 is unaffected. It compares
policies on identical input, where a shared noise floor cancels, and it holds at
three extractor sizes.

## 6. Multiple comparisons (draft)

> **v1 record.** Superseded by §0 (detector v2).

No generation comparison was named before its run: the only generation
falsifiers (commit `a34e751`, 4 September 2026, 23:46 UTC) were committed after
runs 1 and 2 and name neither gap below. Every interval in this document is
therefore re-read with Holm correction within each metric, over the 27
violation-rate comparisons computed across the four runs, 100,000 bootstrap
resamples (`python -m dsg.eval.multiplicity`, `audit/generation/holm.json`; the
family is fixed in `audit/ANALYSIS_PLAN.md`).

| gap (within run) | Δ | raw 95% CI | Holm-adjusted p | Holm-level CI | significant after correction |
|---|---|---|---|---|---|
| digest − no memory (hybrid run) | +0.083 | [+0.025, +0.142] | 0.090 | [−0.004, +0.171] | no |
| digest − no memory (run 1) | +0.075 | [+0.008, +0.142] | 0.365 | [−0.021, +0.175] | no |
| beat retrieval − no memory (retrieval run) | +0.083 | [+0.037, +0.125] | 0.004 | [+0.017, +0.146] | yes |

A gap that is not significant after correction is not evidence of no difference.
The digest gap points the same way in two independent runs (hybrid run and run
1), and neither is significant after correction.

Both gaps also rest on a detector under audit. With the flags whose matched
word is another planted subject's true value removed, neither interval excludes
zero: the digest gap becomes −0.008 [−0.087, +0.071] and the retrieval gap
+0.050 [−0.004, +0.104] (`audit/detector/bound.json`). That is a bound on how
far those coincidences can move the gaps, not a result; the labels will settle
it.
