# Methodology v2 — three layers, and the experiment that is missing

**Status.** Design document. Numbers marked `[measured]` were computed in this
repo and are reproducible from the command given. Numbers marked `[published]`
are from cited work and were verified against the source PDF. Nothing here is
estimated, and no result cell is filled in until its run has produced it.

---

## 0. Why v2 exists

The v1 study (`docs/METHODOLOGY.md`) established a thesis with one positive and
three negatives. It is honest and the numbers reconcile. It has one structural
weakness and four reporting defects.

**The structural weakness.** Layer 2 (does the state *do* anything?) was tested
only against **generation**, which is the hardest possible utility test, and the
answer was a flat negative across five designs. A paper whose entire utility
layer is negative is a weaker paper than one that shows *where the boundary
lies*. We never tested whether the state helps an **interpretation-time** task,
which is (a) what the state is actually shaped for, (b) where established
benchmarks and published SOTA exist, and (c) cheap, because the corpus is
already annotated.

That is the gap v2 fills.

---

## 1. The three layers

| Layer | Question | v1 status | v2 action |
|---|---|---|---|
| **L1 Representation** | Can a maintained state stay coherent while reading? | Positive, well evidenced | Fix 4 reporting defects (§5). No new runs. |
| **L2 Utility** | Does the state help a downstream model? | Negative, generation only | **Add E1** (interpretation) and **E2** (long-horizon generation) |
| **L3 Measurement** | Does the contradiction count measure a text? | Negative, plus a reusable benchmark | Elevate `on_premise` to a *replicated* finding (§6) |

Revised thesis:

> A revision calculus keeps a maintained narrative state internally coherent
> (L1). That coherence transfers to interpretation-time tasks but **not** to
> generation (L2). And the state's own contradiction count is not a valid
> measure of textual consistency (L3). Representation, utility, and measurement
> are three separate problems, and solving the first does not solve the others.

---

## 2. E1 — Prefix-causal quote attribution on PDNC

The core new experiment. It is the only place in this project where a
**legitimate comparison to published SOTA** exists.

### 2.1 The task

For each gold quotation `q` at character span `[s, e)` in a PDNC novel, name the
speaker, conditioned **only** on `text[0:s]` and on state built causally from
`text[0:s]`. The system may never see `text[s:]`.

### 2.2 Why this is novel

Every published PDNC number we found is **non-causal**: the system reads
context on both sides of the quote (a centred window, or a whole chapter chunk),
which includes the following text where the attribution cue usually lives.

| System | PDNC overall | non-explicit | Setting |
|---|---|---|---|
| BookNLP+ | 78.5 | 68.9 | non-causal `[published]` |
| Llama-3 8B zero-shot | **90.6** | **89.1** | non-causal `[published]` |
| Joint scoring, ModernBERT-large (fine-tuned) | **94.5** | **92.4** | non-causal `[published]` |

Sources: Michel, Epure, Hennequin & Cerisara (2024), *Evaluating LLMs for
Quotation Attribution in Literary Texts*, arXiv:2406.11380, Table 1; Michel,
Attali & Epure (2026), *Fast and Accurate Quotation Attribution in Literary
Texts*, arXiv:2608.02359, Table 1. All rows are on PDNC's 22-novel first release with gold
alias lists. BookNLP+ (supervised) and Llama-3 (zero-shot) are scored on
characters with at least ten quotes; the joint-scoring encoder is fine-tuned
under PDNC's 5-fold cross-validation and scored on characters mentioned at least
ten times.

**We found no published number for the prefix-causal setting.** To our
knowledge E1 produces the first one, on an established benchmark, against a
known non-causal ceiling. The item sets differ: E1 scores all 28 novels and
every annotated speaker.

### 2.3 What causality actually removes `[measured]`

This is the number that motivates the experiment. PDNC quote types:

| type | count | share |
|---|---|---|
| Implicit | 16,716 | 45.0% |
| Explicit | 11,185 | 30.1% |
| Anaphoric | 9,202 | 24.8% |
| (unlabelled) | 28 | 0.1% |
| **total** | **37,131** | |

For the 10,743 Explicit quotes whose gold speaker has resolvable aliases, where
does the speaker's name occur within ±250 characters of the quote?

| position of the gold speaker name | count | share |
|---|---|---|
| neither side (tag further away / different surface) | 3,471 | 32.3% |
| **after the quote only — destroyed by a causal cut** | **3,148** | **29.3%** |
| both sides | 2,600 | 24.2% |
| before only | 1,524 | 14.2% |

**So a strict prefix-causal cut removes the decisive lexical cue for 29.3% of
explicit quotes (3,148 of 37,131 quotes, 8.5% of the whole corpus).** The constraint is real and its
cost is now quantified rather than assumed. This is itself a publishable
measurement — it says how much of PDNC's attribution signal is *post-hoc*.

Reproduce: `python -m dsg.eval.causal_audit --report tag-position`

### 2.4 Conditions (a ladder, one mechanism per rung)

Every condition sees an identical candidate set and identical scoring. Only the
evidence changes.

| # | condition | evidence available | isolates |
|---|---|---|---|
| 0 | `prior` | candidate list only, pick corpus-majority speaker | floor |
| 1 | `recency` | last attributed speaker before `s` | trivial dialogue alternation |
| 2 | `text-causal` | `text[s-W:s]` only | what raw prefix text gives |
| 3 | `state-causal` | `text[s-W:s]` + serialised DSG state at `s` | **the state's contribution** |
| 4 | `state-shuffled` | `text[s-W:s]` + a state block from 12 windows earlier | **length/format placebo** |
| 5 | `state-retrieval` | `text[s-W:s]` + state entries for in-scope candidates | conditioning vs dumping |
| 6 | `oracle-noncausal` | `text[s-W:s+W]`, target marked | reproduces the published protocol; **prices causality** |

Condition 4 is the control the first run lacked. Adding state also adds ~1,400
characters between the recent text and the question, so `state-causal` vs
`text-causal` confounds content with prompt length. The placebo is a *real*
state block from the same book taken twelve windows earlier -- same shape,
matched to 0.2% on length, describing the wrong moment, and still causal because
an earlier snapshot covers strictly less text. **`state-causal` −
`state-shuffled` is the contrast that isolates content.** Same control logic as
the blind best-of-4 arm that dissolved a 0.054 generation gain.

Condition 5 is the control that makes the whole thing interpretable: it runs the
literature's own setting with our model and prompt, so the gap between 5 and 3
is the cost of causality *measured on our own system*, not inferred by comparing
across papers.

### 2.5 What each outcome licenses

The experiment is designed to be informative under every result:

- **3 ≫ 2** → the state carries attribution signal that raw prefix text does not.
  This is a **positive utility result** and repairs the L2 hole.
- **3 ≈ 2** → the state adds nothing here either; the L2 negative generalises
  beyond generation, which is a stronger and more surprising negative than v1's.
- **3 ≈ 5** → causality is nearly free on this task once state is present. Strong
  result.
- **3 ≪ 5** → we have priced causality on a benchmark with known SOTA. Still, to our
  knowledge, the first.

No outcome is unpublishable, and none requires a win. **We do not promise to
beat 94.5 and must not imply we will.**

### 2.6 Leakage controls — enforced in code, not by convention

This is where the experiment lives or dies. v1's prefix-causality is enforced at
**window** granularity (`prefix_end = proposal.end` in
`dsg/policies/runner.py:99`), i.e. a proposal may cite anything inside its own
3,200-char window. That is correct and honestly described for the reading study,
where the window *is* the reading step. **It is not sufficient for E1**, where a
quote sits inside a window and the rest of that window is future text.

Mandatory guards:

- **G1 — offset assertion.** Every prompt is built by a single function that
  takes `(text, s)` and can only slice `text[:s]`. A test asserts that no
  assembled prompt shares any 40-character substring with `text[s:]`. This runs
  on every quote, not a sample, and fails the run rather than warning.
- **G2 — no gold at inference.** Report two candidate regimes: *gold candidates*
  (matches the literature's candidate protocol, though not its item set) and *system candidates*
  (derived from causal state, harder, honest). Never mix them in one table.
- **G3 — memorization covariate.** Qwen and Llama have read these public-domain
  novels. Per novel, run name cloze *with our own model over PDNC* and correlate
  it with attribution accuracy (Spearman, permutation test). Michel et al. ran
  name cloze, found it near zero for Llama-3 8B even on canonical novels, judged
  it unreliable for that model class, and used a corrupted-speaker test instead,
  which also found memorization did not explain their gain; if our
  correlation is significant and positive, the result is contaminated and must be
  reported as such. **Not** taken from `gpt4_books`: those numbers are ChatGPT's,
  and the corpora only align for 16 of 28 novels with at least one wrong match
  (`Emma` fuzzy-matches a book about Emma McChesney).
- **G6 — derived text needs provenance, not substrings.** The state digest is
  written by the extractor, so no substring check can vouch for it. Each snapshot
  carries the window index and character offset it was taken at, and is rejected
  if its coverage reaches past the quote. The window *containing* the quote is
  always excluded, because its proposals were extracted from the whole window
  including post-quote text; state therefore lags by up to one window.
- **G4 — book-level splits only.** If anything is ever tuned, split by novel,
  never by quote. Quote-level splits leak a book's cast across the boundary.
- **G5 — no LLM judge.** Scoring is exact match against PDNC gold speaker after
  alias normalisation. Deterministic.

### 2.7 Analysis

Paired bootstrap over the 28 novels, 10,000 resamples, 95% intervals, win/loss
split reported — identical machinery to the reading study
(`dsg/eval/bootstrap.py`), so the statistics need no new validation. Report
overall, explicit, and non-explicit accuracy separately, because the causal
constraint bites almost entirely on the explicit slice (§2.3).

---

## 2.8 Run 1 result `[measured]` — 28 novels, 35,083 quotes/condition

Qwen2.5-7B-Instruct, 1,200-char window, greedy, gold candidate lists (regime
G2a). Paired bootstrap over novels, 10,000 resamples.

| condition | overall | explicit | non-explicit |
|---|---|---|---|
| `prior` | 0.139 | 0.144 | 0.138 |
| `recency` | 0.165 | 0.165 | 0.171 |
| `text-causal` | **0.523** | 0.497 | 0.537 |
| `state-causal` | 0.450 | 0.424 | 0.464 |
| `oracle-noncausal`† | 0.696 | 0.850 | 0.644 |

† superseded: this run's oracle was asked about "the next line" while its
context brackets the quote. Fixed to mark the target inline; rerun pending.

| comparison | Δ | 95% CI | excludes 0 |
|---|---|---|---|
| `state-causal` − `text-causal` | **−0.0730** | [−0.0919, −0.0555] | **yes** |
| `text-causal` − `recency` | +0.3579 | [+0.3253, +0.3887] | yes |
| `recency` − `prior` | +0.0257 | [+0.0098, +0.0419] | yes |
| `oracle` − `state-causal` | +0.2466 | [+0.2239, +0.2702] | yes |

**Three readings, and what each still needs.**

1. *The causality price is 0.173* (0.523 → 0.696), and it is concentrated
   exactly where §2.3 predicted: explicit quotes lose 0.353 while non-explicit
   lose 0.107. The mechanism matches the measurement, which is the strongest
   internal check available here.
2. *The state hurts, −0.073, interval excluding zero.* **Not yet interpretable**
   without `state-shuffled`: adding state also adds 1,400 characters, so this
   may price the block rather than its contents.
3. *G3 is flagged.* ρ = +0.411, permutation p = 0.030. Mean cloze is 0.054, which
   Michel et al. (2024) would read as a failure of the measure rather than as
   absence of recall, and `text-causal` correlates equally (ρ = 0.403). Equal
   correlation with and without state points away from the state and plausibly
   at **book tractability**, without ruling memorization out: famous, small-cast novels are easier
   to cloze *and* easier to attribute. Reported as a complication, not
   explained away, and it wants a difficulty control.

## 3. E2 — the long-horizon generation test

v1's generation negative is real but was measured in a regime that favoured the
baseline it was competing against.

`manuscript-memory-engine/FAILURE_PROFILE_REPORT.md` Part 2 `[measured, prior]`:
advertised context windows are 3–18× larger than usable ones — Qwen2.5-7B holds
to only ~7,292 tokens of its advertised 131,072. That window assumes YaRN rope
scaling; Qwen2.5-7B's native window is 32,768 tokens, and the failure point is a
ladder rung on a quantized Ollama build, not a precise measurement.

v1's `full-context` condition peaked at **5,308–5,398 prompt tokens** at 20
chapters — *below* that breaking point. So every graph condition was competing
against a full-transcript baseline that had **not yet degraded**.

**E2.** Extend to 60 chapters, where `full-context` crosses the usable window.
Pre-registered falsifier, stated here before the run:

> If graph conditioning still fails to beat `full-context` at 60 chapters, the
> L2 negative is established across the regime where the graph was *most*
> favoured, and the conditioning line is closed for good.

Caveat to state in the paper: the ladder covered six models
(`gemma2:9b`, `llama3.1:8b`, `mistral:7b`, `qwen2.5:72b`, `qwen2.5:7b`, `yi:9b`)
and **not** Qwen2.5-3B, the generator. The ~7.3K figure is a nearby proxy, not a
measurement of our generator. E2 should ladder the generator itself first.

### 3.1 E2 on the laptop (fixed 2026-12-21, after the run started, before any chapter was saved or scored)

**The premise above does not hold for this baseline.** `full-context` is not the
raw transcript: `_truncate_head_and_tail` (`dsg/generate/conditions.py`) caps it
at 24,000 characters and always keeps chapter 1, where the canon is planted.
That cap is why v1's transcript peaked at 5.3–5.4k tokens. At 60 chapters it
would still peak there, below the ~7.3k proxy, with the canon still verbatim
in the prompt. Running 60 chapters would not show the baseline degrading.
Going past 20 chapters also means writing new beats, because each premise has
20 and they wrap. The 60-chapter falsifier above is therefore withdrawn as
stated. A test of a baseline that degrades needs a raw-transcript arm with no
head kept; that is not run here.

**What is run.** The question the published runs left open is whether a compact
graph loses to a compact summary because the graph never held the canon. The
read-back digest lost to the writer's own rolling summary by 0.121 (v2, Holm p
0.001). The seeded arms (`canon-*`) hold all of it. The run is `python -m
dsg.generate.local --keep-awake` with Qwen2.5-3B-Instruct at 4 bits through
Ollama. It has 16 stories × 20 chapters of about 500 words, at the published
length, and five arms: `last-chapter`, `full-context`, `rolling-summary`,
`canon-state` and `canon-hybrid`. It is scored by detector v2 and compared only
within itself.

**Analysis** (`dsg/eval/pilot.py`, plan `e2-laptop`). Exact paired sign-flip
test over stories, Holm over three, on violation rate:

| | comparison | question |
|---|---|---|
| primary | `canon-state` − `rolling-summary` | a seeded graph against the writer's own summary, both compact |
| secondary | `canon-hybrid` − `last-chapter` | does the seeded graph add to recent prose? |
| secondary | `canon-hybrid` − `full-context` | does it match the transcript at about a quarter of the tokens? |

The share of the canon broken by chapters 5, 10, 15 and 20 is reported per arm
as a description, with no tests.

**Falsifier.** If `canon-state` does not beat `rolling-summary` (Holm p < 0.05),
then the compact graph's loss is not explained by the state failing to hold the
canon. Seeding fixes the state, and the writer still does no better with it than
with a summary it keeps itself.

**Prediction, stated and not tested.** `canon-hybrid` ≈ `last-chapter`. At this
length the previous chapter already keeps the canon to 3–5% broken. With 16
stories even a graph that broke nothing could not separate from it, because most
stories break nothing in either arm. That comparison is reported, but it is not
where this run has power.

---

## 4. Compute plan

| stage | work | hardware | note |
|---|---|---|---|
| E1 build | assemble 37,131 causal prompts | CPU, local | no model needed |
| E1 pilot | 3 novels × 6 conditions | M4 Pro / MLX 4-bit | validates guards before spend |
| E1 full | 28 novels × 6 conditions | A100 via vLLM | batched; conditions share prompts |
| E1 memo | name-cloze per novel | same | G3 covariate |
| E2 ladder | generator context ladder | A10G | 1 model, cheap |
| E2 full | 30 stories × 6 cond × 60 ch | A100 | ~2× v1 run 4 |

Local pilot first, always. The M4 Pro runs Qwen2.5-7B in 4-bit through
`dsg/llm/mlx_backend.py`, so guards G1–G5 are validated at zero cloud cost
before any GPU is billed.

---

## 5. Reporting defects to fix in v1 (no new runs needed)

**All six are fixed in the README** (§3 reports the scale range and leads with
7B; LitBank is excluded from the mention leg; the shuffled control is stated
per scale; `fig6` is redrawn from `audit/calculus/elaboration_trend.json`; 1.5B
is reported with its parse yield; the test count is current). The
list is kept as the record of what was wrong.

1. **Scale-mixed headline.** v1 pairs "+0.310 mention linking" and "+0.088 CoNLL",
   both 3B — simultaneously the weakest CoNLL and strongest mention cell. The
   ordering inverts at 7B (+0.209 CoNLL, +0.152 mention). Report the range across
   scales, or lead with 7B (the run the headline ladder figure comes from).
2. **LitBank cannot support the mention-linking leg.** It has no quotations, so
   `mention_acc` is 0.000/undefined there — not a measured null.
3. **Shuffled-control claim is 3B-only and reverses at 7B** (narrative elaboration
   ρ=−0.084 p=0.72; shuffled ρ=+0.684 p=0.00088). Restrict it or demote it.
4. **Figure provenance.** `docs/figures/fig6-revision-profile.png` is byte-identical
   to the **LitBank** run's figure, which has no shuffled-control section at all,
   while the prose beside it reports 3B numbers.
5. **1.5B is partly a yield comparison** — parse success 3,226/4,063 (20.6% failure)
   vs 99.9% at 7B. Say so wherever 1.5B is cited as a replication.
6. Test count: 76, not 72.

---

## 6. `on_premise` is a replicated finding, not an anecdote

Two independent instances in this repo, ~2 months apart, different tasks:

| study | date | headline metric | degenerate strategy | denominator that caught it |
|---|---|---|---|---|
| Failure profile | 2026-07-11 | contradiction rate | flag *everything* → 0.000 | `over_flag` (=1.00 for llama3.1:8b, llama3.2:3b, yi:9b) |
| Generation run 1 | 2026-09-04 | violation rate | write off-premise → 0.054 | `on_premise` (1.000 → 0.765) |

State it as a general principle with two supporting instances:
**a headline metric that a degenerate policy can saturate requires a paired
denominator, reported together, always.** This is the most portable contribution
in the project.

---

## 7. Pre-registration is auditable — say so

The v1 falsifiers were committed at **2026-09-03 17:19** (`2934dce`,
`docs/RESEARCH_PLAN.md` §5). The earliest result artifact was uploaded to the
Hub at **2026-09-04 04:18:59**, and the four generation runs ran
**2026-09-04 20:29 → 2026-09-06 04:15**. Two independent timestamped systems,
plan before results in both.

E1 and E2 falsifiers are stated in §2.5 and §3 **of this document, before either
run**, and this document is committed before any E1/E2 artifact exists.

---

## 7a. What the corpus actually required `[measured]`

Three defects surfaced only by running the guards against real PDNC. Each would
have silently inflated a causal number, and none is visible in the corpus
documentation.

| defect | scale | consequence if unguarded |
|---|---|---|
| split quotes annotated as several spans | 10,734 / 37,131 (**28.9%**) | the interjected `," said Elizabeth, "` is handed to the model as part of "the quote" |
| speech tags shorter than a shingle | every explicit tag (~20 chars vs 40) | a shingle-based leak check sees nothing and passes |
| spans not in document order | 5 / 37,131 (0.01%) | `spans[0][0] > spans[-1][1]`, so the quote's range inverts |

The first two inflate accuracy; the third crashes. The lesson worth a paragraph
in the paper is that PDNC's span annotation is messier than its reputation, and a
published causal-attribution number needs this scaffolding to be trustworthy.

Effective N after dropping quotes whose gold speaker has no resolvable alias:
**35,083** of 37,131 quotes, 28 novels.

## 8. Claims that remain forbidden

Carried forward from v1 and still binding:

- Not competitive with supervised coreference (81.27 CoNLL on LitBank,
  MEIC-DT `[published, verified]`). Our identity plane is an unsupervised
  alias-string partition, a different item set.
- The contradiction rate does not measure textual consistency (AUC 0.394).
- No "first" claim without "to our knowledge".
- The `SUPERSEDE`/`REVISE` distinction is not ours: it is Katsuno & Mendelzon's
  (1991) update versus revision.
- The generation gaps were not pre-specified; report them with Holm-corrected
  intervals (`audit/generation/holm.json`).
- The 0.492 canon-capture figure does **not** rule out an extraction ceiling. It
  shows half the canon was present and unused. Say that instead.
- The `manuscript-memory-engine` "Graph 0.816 vs Long-Context 0.653" comparison
  is **invalid** — the graph reads gold PDNC speaker labels for neighbouring
  quotes while the baselines read raw prose. Do not cite it.

---

## 9. Open issues

### 9.1 The violation checker misattributes facts across characters `[observed]`

`CanonFact.check` (`dsg/generate/canon.py`) flags a violation when a
contradicting value appears within 220 characters of *any* mention of the
fact's subject. It never asks whose attribute the value is. When another
character's description sits near the subject's name, that character's
attribute is charged to the subject.

Seen in the prose smoke run `gen-qwen7b-prose-smoke` (2026-10-09), story00,
whose canon gives Hesper grey eyes and Odell amber eyes:

- Classic, chapter 1: `s00f00` (Hesper's grey eyes) flagged on *"Hesper
  nodded, her eyes narrowing … Odell, with his amber eyes and mysterious
  demeanor"*. The amber eyes are Odell's, and that is correct canon.
- Prose, chapter 2: `s00f00` flagged on *"Silas stood up, his amber eyes
  reflecting the same melancholy"*. The amber eyes are given to Silas, which is
  wrong but contradicts no planted fact; Hesper is merely named nearby.

The checker does not even need a second character. Any word from a fact's
closed vocabulary near the subject's name counts, whatever it describes. Two
more from `gen-qwen7b-prose-smoke2` (2026-10-09), story00, prose arm,
chapter 1:

- `s00f00` (Hesper's grey eyes) flagged on *"a modest cottage stood, painted a
  dull blue with green shutters. Hesper sat at her kitchen table"*. "Blue" and
  "green" are the cottage's paint; they are in the eye-colour vocabulary.
- `s00f07` (Hesper works as a cartographer) flagged on *"Halloran, the village
  bookbinder, entered"*. That is Halloran's trade, and correct canon;
  "bookbinder" is in the trade vocabulary and Hesper is named nearby.

Both violations that the smoke run charged to this chapter are false
positives. This is not specific to the prose template. **Every published generation
result uses the same checker**, so its violation rates include false positives
of this kind. Any condition whose prose packs several characters into a short
span is penalised more. A planted cast that shares a vocabulary (two
characters with eye-colour facts, as every premise has) makes the collision
routine, not rare.

**Measured, and fixed `[measured]`.** The audit (`audit/detector/`, rules in
`audit/ANALYSIS_PLAN.md`) labelled 649 rows. v1's stratum-weighted precision is
0.120 [0.076, 0.176] over all rows and 0.124 [0.068, 0.198] on the held-out
half; by condition it is 0.036 in the digest arm and 0.318 with no memory, so
the bias was not shared: it fell hardest on the arms that describe many
characters. Detector v2 (`dsg/generate/binding.py`) binds each value to its
holder (possessive, nearest name in the sentence, or the previous sentence) and
scores 0.741 [0.481, 0.981] precision and 0.743 [0.527, 0.922] recall on the
held-out half, with rules written from the dev half only
(`audit/detector/estimates.md`). Every published run is rescored under v2
without regeneration; the restated findings are in
`docs/GENERATION_FINDINGS.md` §0. v2 also reads synonyms and out-of-vocabulary
values (`golden` hair, a `potter`), which v1 never counted. Its figures stay
provisional until the remaining overlap disagreements are adjudicated.
