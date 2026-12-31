# DSG research findings and benchmark comparison, 30 December 2026

> Newer results with larger models: [BENCHMARK_RESULTS_2026-12-31.md](BENCHMARK_RESULTS_2026-12-31.md).

This file brings together the benchmark runs of 30 December 2026, the comparison with published scores, and the literature survey. It is based on the repo at `c9013bc`. Earlier results stay in [FINDINGS.md](FINDINGS.md), [GENERATION_FINDINGS.md](GENERATION_FINDINGS.md) and [METHODOLOGY_V2.md](METHODOLOGY_V2.md).

**Contents:** [1. Summary](#1-summary) · [2. Scoreboard](#2-scoreboard) · [3. How the runs were done](#3-how-the-runs-were-done) · [4. Plain-model results](#4-plain-model-results) · [5. PDNC with DSG state](#5-pdnc-with-dsg-state) · [6. FactConsolidation with DSG](#6-factconsolidation-with-dsg) · [7. What was not run](#7-what-was-not-run) · [8. What can be claimed](#8-what-can-be-claimed) · [9. Related work](#9-related-work) · [10. How DSG differs](#10-how-dsg-differs) · [11. What DSG has missed](#11-what-dsg-has-missed) · [12. Research questions](#12-research-questions) · [13. Next steps](#13-next-steps) · [14. Records](#14-records)

## 1. Summary

1. **Our 7B model trails the larger published models on most benchmarks.** Plain Qwen2.5-7B, without DSG, scores below the chosen published result on four of five measures. The fifth, EvolvTrip, is far above the paper's score for the same model, and that gap is unexplained.
2. **DSG state lowers quote attribution.** On PDNC, adding state to the same preceding text changes accuracy from 54.1% to 45.8%, and it is lower on all 22 novels.
3. **DSG as it ships does not clearly help with changed facts.** On FactConsolidation single-hop it scores 39% against 34% for the plain model, which is within noise. `SUPERSEDE` never fired.
4. **The update rule works when its inputs are right.** With this dataset's relations made single-valued and with perfectly parsed facts, single-hop accuracy reaches 87%. A one-line "keep the newest" rule reaches 92%, so this benchmark does not show an advantage for DSG's calculus.
5. **Two parts limit DSG here:** a fixed list of story relations, and an extractor that misses many facts.
6. **The strongest contributions are the measurements:** a character-level causal cutoff, leakage checks, and audits against human labels. The broad claim to be the "first prefix-causal narrative graph" is no longer safe.

## 2. Scoreboard

![Radar chart comparing plain Qwen2.5-7B with one published score on each of five benchmarks](figures/fig7-benchmark-radar.svg)

*"Ours" is plain Qwen2.5-7B (4-bit) with no DSG graph. Each axis uses a different published model, and some of our runs use subsets, so the shape is not a ranking.*

### Our model against published scores

| Metric | Ours | Published | Likely reason for the gap |
|---|---|---|---|
| PDNC quote attribution | 80.5% | 90.6% (Llama-3-8B) | Different model, and not like for like: we ran the 6 shortest novels, they ran all 22 |
| FactConsolidation 6K, single-hop | 34% | 92% (GPT-4o) | Much smaller model; 63 of its 66 errors gave the outdated fact |
| FactConsolidation 6K, multi-hop | 3% | 28% (GPT-4o) | Chained lookups on top of changed facts are hard for a 7B model |
| FlawedFictions, plot-hole detection | 48% | 76% (Claude 3.5 Sonnet) | Chance level: it reports an error in 82% of clean stories |
| EvolvTrip, character questions | 88.5% | 54.2% (Qwen2.5-7B) | Unexplained; prompt or scoring may differ. Do not claim a win |

These are not always the best published scores. o4-mini reaches 100% and 80% on FactConsolidation 6K, and a fine-tuned system reaches 94.5% on PDNC.

### DSG against our own baseline

| Metric | With DSG | Without DSG | Reading |
|---|---|---|---|
| PDNC attribution, text before the quote only | 45.8% | 54.1% | State lowers accuracy. Whether its content or the longer prompt is to blame is not known |
| FactConsolidation, single-hop | 39% | 34% | Within noise (p = 0.49) |
| FactConsolidation, multi-hop | 5% | 3% | Within noise (p = 0.69) |

## 3. How the runs were done

| Item | Setting |
|---|---|
| Model | `mlx-community/Qwen2.5-7B-Instruct-4bit`, greedy decoding, `mlx_lm` 0.32.2 |
| Hardware | Apple M4 Pro laptop, 24 GB, one job at a time, no thermal warning |
| Subsets | EvolvTrip: random, seed 0. FlawedFictions: random, seed 0, half with errors. PDNC: the six novels with the fewest text chunks |
| Ranges | 95% Wilson intervals for question sets; 95% bootstrap over novels for PDNC |
| Paired tests | Exact two-sided sign test on questions where the two versions disagree, with no correction for multiple comparisons |
| Judge | None. All scoring is by exact rules |

The PDNC results in section 5 come from an earlier saved run of Qwen2.5-7B-Instruct on a cloud GPU, rescored on the published item set. They were not rerun on the laptop.

## 4. Plain-model results

None of these runs uses the DSG graph.

| Benchmark | Subset | Score | 95% range | Runtime |
|---|---|---|---|---|
| PDNC, all quotes | 6 of 22 novels, 5,213 quotes | 80.5% | 73.2–87.8 | 47 min |
| FactConsolidation 6K, single-hop | 100 questions | 34% | 25.5–43.7 | 82 s for both |
| FactConsolidation 6K, multi-hop | 100 questions | 3% | 1.0–8.5 | (included above) |
| FlawedFictions, detection | 200 of 414 stories | 48% | 41.2–54.9 | 32 min |
| FlawedFictions, detection and location (CEEval-Full) | same 200 | 16% | 11.6–21.7 | (included above) |
| EvolvTrip, plain | 200 of 779 questions | 88.5% | 83.3–92.2 | 24 min for all three |
| EvolvTrip, with mental-state triples | same 200 | 91.0% | 86.2–94.2 | (included above) |
| EvolvTrip, options shuffled | same 200 | 87.0% | 81.6–91.0 | (included above) |

### 4.1 PDNC quote attribution

Protocol: the authors' released text chunks and prompts from [Michel et al. 2024](https://arxiv.org/abs/2406.11380). The model sees text on both sides of each quote. Our parser also accepts `quote_id_1` style keys, a small departure from their code. Accuracy is averaged over novels.

| System | Novels | All | Explicit | Other |
|---|---|---|---|---|
| **Ours, Qwen2.5-7B 4-bit** | 6 | **80.5** | 83.7 | 77.9 |
| Llama-3-8B (published) | 22 | 90.6 | 94.7 | 89.1 |
| BookNLP+ (published) | 22 | 78.5 | 98.6 | 68.9 |
| ChatGPT (published) | 22 | 71 | not listed here | not listed here |
| [Michel et al. 2026](https://arxiv.org/abs/2608.02359), fine-tuned | see paper | 94.5 | not listed here | 92.4 (non-explicit) |

| Novel | Quotes | Our accuracy |
|---|---|---|
| Alice's Adventures in Wonderland | 711 | 96.1% |
| The Sign of the Four | 771 | 85.0% |
| Daisy Miller | 648 | 81.9% |
| The Man Who Was Thursday | 1,024 | 80.0% |
| The Mysterious Affair at Styles | 1,663 | 73.8% |
| The Sport of the Gods | 396 | 66.2% |

**Caution:** the shortest novels may be easier, and all of these books may be in the training data of our model and the published ones.

### 4.2 FactConsolidation

Protocol: the 6K-context sets from [MemoryAgentBench](https://arxiv.org/abs/2507.05257), with its long-context prompt and its substring-match score. The list has 455 numbered facts, and a later fact overrides an earlier one. Many of the newer facts are deliberately false in the real world.

| System | Single-hop 6K | Multi-hop 6K | Single-hop 32K | Multi-hop 32K |
|---|---|---|---|---|
| **Ours, Qwen2.5-7B 4-bit** | **34** | **3** | not run | not run |
| GPT-4o (published) | 92.0 | 28.0 | 88.0 | 10.0 |
| o4-mini (published) | 100.0 | 80.0 | 61.0 | 14.0 |

**What goes wrong:** the answer had been overridden in 73 of the 100 single-hop questions. The model gave the old value in 63 of them and the new one in 9. For example, it says goaltender belongs to ice hockey when the newer fact says pesäpallo.

### 4.3 FlawedFictions

Protocol: the official prompt and scoring code from [FlawedFictions](https://arxiv.org/abs/2504.11900). CEEval-Full also requires quoting the right lines.

| System | Detection accuracy | CEEval-Full |
|---|---|---|
| **Ours, Qwen2.5-7B 4-bit** | **0.48** | **0.16** |
| Llama-3.1-8B (published) | 0.50 | 0.10 |
| Qwen2.5-32B (published) | 0.53 | 0.31 |
| Llama-3.3-70B (published) | 0.57 | 0.38 |
| o1 (published) | 0.71 | 0.65 |
| Claude 3.5 Sonnet (published) | 0.76 | 0.67 |
| Human (published) | 0.76 | 0.68 |
| Always answering "no error" | 0.50 | 0.50 |

**What goes wrong:** the model says there is an error in 80% of all stories. It catches 78% of the real ones and wrongly flags 82% of the clean stories, so it does not tell the two apart.

### 4.4 EvolvTrip

Protocol: the out-of-distribution test set from [EvolvTrip](https://arxiv.org/abs/2506.13641), using the prompts supplied with the data.

| System | Without triples | With triples |
|---|---|---|
| **Ours, Qwen2.5-7B 4-bit, 200 questions** | **88.5** | **91.0** |
| Qwen2.5-7B (published) | 54.21 | 54.34 |
| Qwen3-8B, fine-tuned (published) | 54.25 | 58.12 |

**This is not a win.** The same model family scores about 34 points higher here than in the paper, and we cannot explain it.

- **The answer key is lopsided.** "B" is correct for 433 of the 779 questions, so always answering B scores 55.6%, above the published 54.21%.
- **Answer position does not explain our score.** Shuffling the options still gives 87.0%.
- **Triples make no clear difference.** They fix 14 questions and break 9.

## 5. PDNC with DSG state

This saved run covers all 22 novels in the published item set (24,758 quotes, speakers with at least ten quotes). The window is 1,200 characters. In the first three rows the model sees only what comes before the quote.

| Setup | All | Explicit | Non-explicit | 95% range (all) | Change from text only |
|---|---|---|---|---|---|
| Preceding text only | 54.1 | 51.8 | 55.8 | 49.6–58.5 | – |
| **Preceding text + DSG state** | **45.8** | 44.3 | 47.2 | 41.8–50.1 | **−8.3** (−10.8 to −6.0), better on 0 of 22 novels |
| **Preceding text + retrieved DSG state** | **48.9** | 47.8 | 50.2 | 45.0–53.1 | **−5.2** (−7.3 to −3.2), better on 3 of 22 |
| Text on both sides, no DSG | 70.2 | 88.9 | 65.2 | 65.2–75.0 | +16.2 (13.3 to 18.8), better on 21 of 22 |

- **The causal cutoff is costly.** Hiding the text after the quote costs about 16 points, so these figures should not be compared directly with systems that read both sides.
- **State still loses under the same rule.** The cause is open: the placebo that would separate the state's content from a longer prompt did not run correctly (see `state-shuffled` in the [README](../README.md)).
- **Retrieving relevant state hurts less** than showing the whole state.

## 6. FactConsolidation with DSG

This test asks whether DSG can fix the plain model's outdated answers. DSG reads the 455 facts eight at a time and builds its state. The model then answers from DSG's live facts instead of the raw list. The questions, answering model, prompt and scoring are the same as in section 4.2.

The original five versions were fixed before any full-run score was seen. The two "perfect facts" versions were added after a three-question trial showed that the extractor was missing facts.

### 6.1 Scores

| Version | Single-hop | Multi-hop | Live facts |
|---|---|---|---|
| Plain model, full fact list | 34% (25.5–43.7) | 3% (1.0–8.5) | 455 in the list |
| **DSG as it ships** | **39%** (30.0–48.8) | **5%** (2.2–11.2) | 246 |
| Adapted DSG | 50% (40.4–59.6) | 10% (5.5–17.4) | 285 |
| Adapted, all updates off | 38% (29.1–47.8) | 3% (1.0–8.5) | 340 |
| Adapted, exact name matching | 51% (41.3–60.6) | 9% (4.8–16.2) | 286 |
| DSG as it ships, perfect facts | 36% (27.3–45.8) | 5% (2.2–11.2) | 437 |
| **Adapted DSG, perfect facts** | **87%** (79.0–92.2) | **14%** (8.5–22.1) | 293 |
| Newest facts only, no DSG | 92% (85.0–95.9) | 21% (14.2–30.0) | 294 |

- **Adapted** means the extraction prompt lists this dataset's relations, and every relation may hold only one live value. That tuning used the fact list, not the questions or answers. It is **not DSG's standard behaviour**.
- **Perfect facts** means the facts were parsed by a hand-written script instead of the model.

### 6.2 Paired comparisons

| Comparison | Single-hop: gained / lost | p | Multi-hop: gained / lost | p |
|---|---|---|---|---|
| DSG as it ships vs plain | 19 / 14 | 0.49 | 4 / 2 | 0.69 |
| Adapted vs plain | 26 / 10 | 0.011 | 8 / 1 | 0.039 |
| Adapted, perfect facts vs plain | 54 / 1 | < 0.001 | 13 / 2 | 0.007 |
| Adapted, updates on vs off | 18 / 6 | 0.023 | 8 / 1 | 0.039 |

### 6.3 Which operations fired

| Version | `SUPERSEDE` | `REVISE` | `ELABORATE` overwrites | Outdated facts still live, of 158 |
|---|---|---|---|---|
| DSG as it ships | 0 | 0 | 5 | 80 |
| Adapted | 15 | 0 | 40 | 67 |
| Adapted, exact name matching | 14 | 0 | 41 | 73 |
| DSG as it ships, perfect facts | 16 | 2 | 0 | 138 |
| Adapted, perfect facts | 160 | 2 | 0 | 4 |

"`ELABORATE` overwrites" counts changes to a fact's value. It leaves out `ELABORATE` steps that only name or confirm an entity. The last column is counted by text matching, so treat it as approximate.

### 6.4 Why it behaves this way

1. **The relation list is too narrow.** DSG knows story relations such as location and marriage. Anything else is treated as able to hold several values at once, so an old and a new value both stay live.
2. **The extractor misses facts.** It produced 251 facts from 455 with DSG's own prompt, and 345 with the adapted prompt.
3. **Many updates bypass `SUPERSEDE`.** Low-confidence facts are overwritten by `ELABORATE`, even when the new value contradicts the old one. The old value survives only in the log, not in the state. [FINDINGS.md](FINDINGS.md) already notes this rule in the reading study.
4. **Fuzzy name matching is not the problem here.** Exact matching gives nearly the same scores.
5. **Multi-hop is also limited by the model.** Even a perfect list of current facts gives only 21%.

### 6.5 Examples

| | Question | Correct | Plain model | DSG | Why |
|---|---|---|---|---|---|
| Helped (adapted) | Which sport is goaltender associated with? | pesäpallo | ice hockey | pesäpallo | The older fact was no longer in the state |
| Helped (adapted) | Which country was rugby union created in? | India | England | India | The older fact was no longer in the state |
| Hurt (adapted) | Which university was Joan Didion educated at? | University of California, Berkeley | University of California, Berkeley | Bowdoin College | The correct fact is missing from the state |
| Hurt (as shipped) | Who performed Meredith Grey? | Ellen Pompeo | Ellen Pompeo | Derek Shepherd | The correct fact is missing from the state |

## 7. What was not run

| Benchmark | Reason | Published reference |
|---|---|---|
| [ConStory-Bench](https://arxiv.org/abs/2603.05890), errors per 10K words | Its checker uses o4-mini, a paid model | See the paper |
| [Narrative World Model](https://arxiv.org/abs/2607.05577) public questions | No public download found; its reader is Opus 4.8 | 0.625, against 0.516 for Graphiti |
| PDNC on the other 16 novels | Kept to a small first run | – |
| FactConsolidation above 6K context | Kept to a small first run | Section 4.2 |
| FlawedFictions, long stories | Kept to a small first run | Best CEEval-Full 0.53 (o1) |

## 8. What can be claimed

**Supported**

- A causal cutoff costs about 16 points on PDNC for this model and window.
- DSG state, as currently built and shown to the model, lowers PDNC attribution.
- The plain 7B model mostly fails FactConsolidation single-hop by giving outdated facts.
- When outdated facts are removed correctly, the same 7B model gets close to GPT-4o's published single-hop score.

**Not supported**

- That DSG beats the plain model on FactConsolidation. The shipped version's gain is within noise; the larger gains come from versions tuned to this dataset.
- That DSG's calculus beats a simple "newest wins" rule. Here that rule scored higher.
- That we beat EvolvTrip.
- That our 80.5% on PDNC ranks above or below any published system.

## 9. Related work

This survey adds to [RELATED_WORK.md](../paper/RELATED_WORK.md) and does not replace it. Every paper linked here was opened as a PDF; the abstract and the passages on method, evaluation and limits that bear on DSG were read, not every page. Most are 2025–26 preprints. "None found" means none turned up in about 18 web searches; it is not proof that none exists. Statements marked *(inference)* are this review's, not a paper's.

### 9.1 Systems that restrict what can be known at a point in the story

| Paper | What it does | Benchmark, baselines, metric | Compared with DSG |
|---|---|---|---|
| [Narrative World Model](https://arxiv.org/abs/2607.05577) (2026) | Typed temporal story graph with validity intervals. The cutoff is applied when records are written and again when they are retrieved. | 176 private multi-hop questions and 576 public items, against Graphiti, GraphRAG and RAG, with one fixed Opus 4.8 reader. 0.898 vs 0.574 against Graphiti on the private set. | **Closest competitor.** Chapter-level cutoff; scored by question answering, not by whether the state is correct. |
| [Bookmarks](https://arxiv.org/abs/2605.14169) (2026) | Reads a storyline from the start with empty memory, keeps the full preceding text, and updates ordered state notes on demand. | 6 storylines, 47 characters, 9,537 cases; next-action prediction scored by an LLM judge (93.7% agreement with humans). Mystery-game questions: 45.4% vs 39.4%. | Also reads forward only. Its lesson: keep the raw text, because compressed state loses detail. |
| [TimeChara](https://arxiv.org/abs/2405.18027) (2024) | Tests whether role-played characters reveal knowledge from later in the story. | 10,895 generated items, 14 characters, 4 novel series; LLM judge given time and place labels. | Tests a model's knowledge boundary, not a maintained state. |
| [Living the Novel](https://arxiv.org/abs/2512.07474) (2025) | Character chat over a graph tagged with story time; only earlier spans can be retrieved. | One novel, automatic tests, a lab study and a 5-day diary study. | Same constraint, product setting. |
| [MeReader](https://arxiv.org/abs/2611.18513) (2026) | Offline reading assistant limited to the reader's position. | 600 queries over 3 books; spoilers checked against forbidden keywords. | Shows spoiler-safe reading is a real use. Small test. |

### 9.2 Story graphs and dynamic character state

| Paper | What it does | Benchmark, baselines, metric | Compared with DSG |
|---|---|---|---|
| [NS-ST-GraphRAG](https://arxiv.org/abs/2609.05139) (2026) | Graph with chapter and narrative-time coordinates; rules check each extracted relation. | Red-Chamber-QA, 120 held-out questions. 0.733 vs 0.675 for a plain window baseline, not significant (p = 0.092). | Same pattern as DSG: the structure is sound, but its gain over plain text is unproven. |
| [EvolvTrip / LitCharToM](https://arxiv.org/abs/2506.13641) (2025) | Graph of characters' beliefs, desires, emotions and intentions over time. | GPT-4o-generated multiple-choice questions, checked by people. | Tracks what characters think; DSG does not. Run in section 4.4. |
| [Shadow-Loom](https://arxiv.org/abs/2605.02475) (2026) | World graph with story order and telling order on every event. | 20 bundled plot fixtures; no quantitative evaluation, per the repo's earlier full read. | Really separates the two clocks. DSG represents both but currently sets them to the same value. |
| [Chen](https://arxiv.org/abs/2608.21364) (2026) | Defines revision versus delayed elaboration. | One seven-panel example, no empirical test. | DSG's conceptual source. |
| [Nonlinear narrative corpus](https://arxiv.org/abs/2610.21468) (2026) | 83 published works annotated in story order and telling order. | 19 models, 3,528 judgments from 71 readers; 307 `REVEALS` edges. | A possible source of the reveals DSG's corpus lacks. |

### 9.3 Memory systems that handle changed facts

This area moved quickly in 2026, and `RELATED_WORK.md` covers little of it.

| Paper | Main result | What it means for DSG |
|---|---|---|
| [STALE](https://arxiv.org/abs/2605.06527) | 400 implicit-conflict scenarios. Best model 55.2%; a memory that decides at write time takes GPT-4o-mini from 8.7% to 68.0%. | The best evidence that explicit revision can help. |
| [MEME](https://arxiv.org/abs/2605.12477) | 100 episodes, 6 systems. Questions that depend on another changed fact: 2–3% accuracy. | Tests the retraction cascade that DSG implements but has not evaluated. |
| [RECON](https://arxiv.org/abs/2607.16716) | 1,604 questions on 50–100K-token case files. No real system exceeds 22.4%. | Includes retracted evidence, so it is close to `REVISE`. |
| [StateGraph](https://arxiv.org/abs/2611.02912) and [PACMI](https://arxiv.org/abs/2610.05732) | Spread invalidation through dependencies and keep old values as history (50 and 100 author-built cases). | Neither has a "was never true" status. |
| [Agent Zero Memory](https://arxiv.org/abs/2608.29606) | Says its timeline distinguishes a superseded fact from its correction. | Nearest wording to DSG's split; no test of that decision was found in the paper. |
| [Supersede](https://arxiv.org/abs/2606.27472) | Swapping full context for a bounded memory cuts accuracy from 92% to 77%. | Independent support for the finding that compact state can hurt. |
| [Raw-RAG](https://arxiv.org/abs/2610.30755) | Plain retrieval over raw history ranks first in 6 of 7 settings. Turning **off** Mem0's updates and deletions raises LoCoMo accuracy by 2.06 points. | **Direct challenge to the case for revising.** A reviewer will ask for this baseline. |

### 9.4 Generation and consistency

| Paper | Benchmark and metric | Result relevant to DSG |
|---|---|---|
| [NSTAgent](https://arxiv.org/abs/2609.35759) (2026) | 10K–100K words; LLM-judged errors per 10K words; compared with a rolling summary. | At 20K words: 8.35 with state, 9.40 without it, 10.92 for the summary. State can help with a strong model and longer text. |
| [NarraWorld](https://arxiv.org/abs/2609.32401) (2026) | Three writing benchmarks against Mem0, Graphiti and full context. | Human-rated error density ties full context (0.095 vs 0.096). |
| [DOME](https://aclanthology.org/2025.naacl-long.63/) (NAACL 2025) | 20 stories; conflicts found in its own graph, then judged by an LLM; human ratings. | Memory cuts the conflict rate from 4.52 to 0.56. Its metric relies on the kind of graph being tested, the circularity DSG identified in its own 0.000 score *(inference)*. |
| [Topo-Narrator](https://aclanthology.org/2026.aacl-long.302/) (AACL 2026) | 100 premises, about 13K words, three LLM judges plus people. | Separate structures for characters, plot and places. |
| [Remember Me](https://arxiv.org/abs/2612.02922) (2026) | 50 stories per arm; how many characters persist across chapters. | Small gains (d ≤ 0.28). The arms used different temperatures. Persistence is not consistency. |
| [ConStory-Bench](https://arxiv.org/abs/2603.05890) (2026) | 2,000 prompts, 8–10K words, LLM checker, errors per 10K words. | The emerging standard. Not run here: its checker is a paid model (section 7). |
| [FlawedFictions](https://arxiv.org/abs/2504.11900) (COLM 2025) | Plot holes inserted into human stories; detection and location scored. | On longer stories the best model scores 0.53, where always answering "no error" scores about 0.50. Our run is in section 4.3. |

### 9.5 Attribution and identity

- [Michel et al. 2024](https://arxiv.org/abs/2406.11380) prompt with 4,096-token chunks, so the model sees text after the quote. They also introduce corrupted-speaker guessing, a stronger memorization test than the name cloze DSG uses.
- [Michel et al. 2026](https://arxiv.org/abs/2608.02359) reach 94.5% on PDNC. **No other prefix-causal PDNC number was found**, so that "first" claim still looks sound.
- [BookCoref](https://arxiv.org/abs/2507.12075) offers book-scale coreference labels, including *Pride and Prejudice*. Not yet used by DSG.

## 10. How DSG differs

| Aspect | Common practice | DSG |
|---|---|---|
| Cutoff | None, or by chapter, scene or page | Character offset, checked on every item |
| Conflicting facts | Newest wins, or the old value is kept as history | Tries to separate "the world changed" from "the reader was wrong" |
| What is scored | Answers or stories, often by an LLM judge | The state itself, against human labels, with no LLM judge in a primary metric |
| Detector validity | Often assumed | Measured, then replaced when it failed |
| Models | Often GPT, Claude or DeepSeek | Qwen2.5 1.5B–7B only |

The first row survives this review. The second is distinctive as an *idea*, but its accuracy does not yet support it. The third and fourth are real strengths, and more unusual in this literature than the graph.

### Suggested claim

> To our knowledge, DSG is the first narrative-state system to enforce prefix causality at character level on every evaluated item, and to audit its change-versus-error decisions against human labels. That audit shows the decision is rarely needed in this corpus and is not yet made reliably.

Avoid "first prefix-causal narrative graph". [RELATED_WORK.md](../paper/RELATED_WORK.md) says no prior system builds narrative state under a strict prefix-causal constraint with an implemented revision calculus. Narrative World Model already enforces a causal cutoff when writing and when reading, by chapter. DSG's character-level cutoff is the part to claim.

## 11. What DSG has missed

### 11.1 The audit's most important reading

From `audit/calculus/estimates.md` (7B, 250 rows, **provisional**; 26 label disagreements unresolved, κ = 0.21):

| Human label | Share of sampled clashes, weighted |
|---|---|
| `SUPERSEDE` | 0.478 |
| Extraction error (not a real clash) | 0.344 |
| `ELABORATE` | 0.165 |
| `REVISE` | 0.012 (at most 0.126 if every unsure row counted) |

- The calculus matches the label on 0.242 of clashes; always-`SUPERSEDE` would match on 0.478. On the held-out half the figures are 0.292 and 0.437.
- Among real clashes, that is 0.369 against roughly 0.73 (0.478 ÷ 0.656).
- When the clash is real, keeping the newer value is right 0.986 of the time. A plain "newest wins" rule would therefore get the *current* value right almost always. Section 6 points the same way: "newest facts only" scored 92% there, above every DSG version.

*(Inference)* The operation label can matter only for questions about the past, such as what was true, or believed, at chapter 5. DSG has no such test. The larger problem is extraction: about a third of clashes are not real.

### 11.2 Missing baselines

1. **Always-`SUPERSEDE`**, for the calculus audit.
2. **Append-only with timestamps, newest value shown.** The current append-only arm is scored on holding rival values, which it cannot avoid.
3. **Raw-text retrieval over the prefix**, for attribution and generation (Raw-RAG).
4. **An existing temporal graph**, such as Graphiti, on the same text.
5. **An LLM that chooses the operation**, compared with the lexicon.

### 11.3 Missing metrics and data

- Questions about past states and past beliefs.
- Whether retracting a fact correctly retracts what depended on it (MEME, RECON).
- ConStory-Bench errors per 10K words, so generation results can be compared with other papers.
- Mention-level identity scores (BookCoref).
- What each *character* knows, which NWM, NarraWorld and EvolvTrip all model.
- Text rich in reveals: mysteries, disguises, unreliable narrators.

### 11.4 Threats to validity

| Threat | Why it matters |
|---|---|
| Planted canon never changes | The generation test never exercises revision, the main mechanism. |
| Short stories, 3B writer | About 10K words. NSTAgent's gap over a summary widens beyond that, with much stronger models. |
| One model family | Negative results may be specific to Qwen2.5. |
| `state-shuffled` ran without its placebo | The −0.078 attribution cost of state may come from length, not content. |
| Low calculus agreement (κ = 0.21) | The labels may be ambiguous, so 11.1 could move after adjudication. |
| Famous novels | The name-cloze result neither confirms nor rules out memorization. |
| Detector v2 recall is 0.743 | About a quarter of true violations are missed; if misses differ by arm, comparisons shift. |

## 12. Research questions

Ordered by value for effort.

**RQ1. Does choosing an operation beat always choosing `SUPERSEDE`?**
Use the 250 existing labels after adjudication; no GPU needed. *DSG fails if* the calculus does not beat the constant rule on the held-out half. On provisional labels, it fails.

**RQ2. How often does fiction actually make its reader wrong?**
Label clashes in reveal-heavy stories and in ordinary novels, using the nonlinear corpus to find candidates. A `REVEALS` edge marks a late explanation, not necessarily a contradiction, so new labels are needed. *DSG's premise is weak if* true `REVISE` stays near 1% even there.

**RQ3. When does revision history help answer a question?**
Ask about the present ("where does she live?"), the past ("where did she live in chapter 3?") and past belief ("what did the reader think then?"). Compare DSG, timestamped append-only and raw-text retrieval. *DSG fails if* it does not win on the last two.

**RQ4. How much does cutoff size matter?**
Score the same PDNC quotes with character-level and chapter-level cutoffs. The 3,148 explicit quotes whose only name cue comes just afterwards should mostly become easy again under a chapter cutoff *(inference)*. A large gap would show that chapter-safe systems still see locally decisive future text. This is DSG's clearest route to a distinctive result.

**RQ5. Does state help once the canon changes?**
Plant facts that change mid-story and compare seeded state, rolling summary, previous chapter and full text. *DSG fails if* seeded state is no better than the summary at avoiding stale facts.

**RQ6. Are the negatives about state, or about small models?**
Repeat one attribution contrast and one generation contrast with a second model family, including a correct length placebo.

## 13. Next steps

1. **Fix the relation list.** Let DSG treat unfamiliar relations as single-valued when they should be, and test the change on a dataset it was not tuned on.
2. **Improve extraction.** Measure how many facts are missed before measuring anything downstream.
3. **Review the low-confidence `ELABORATE` rule**, which overwrites contradicting values.
4. **Add "newest wins" and plain retrieval as standard baselines** in every DSG comparison.
5. **Adjudicate the audit disagreements** (54 for the calculus, 4 for the detector), then settle RQ1.
6. **Narrow the "first" claim** and add Narrative World Model's causal cutoff to `RELATED_WORK.md`.
7. **Finish the planned E2 run**, which tests seeded state against a rolling summary.
8. **Run RQ4**, which needs no new annotation.
9. **Explain the EvolvTrip gap** by checking the paper's exact prompt and scoring.
10. **Run PDNC on all 22 novels**, so the comparison with published systems is like for like.
11. **Decide on RQ2 and RQ3 from the RQ1 result.** If `REVISE` stays rare, lead the paper with the measurement findings and present the calculus as a tested idea that did not pay off here.

## 14. Records

- **In the repo:** this file, the [chart](figures/fig7-benchmark-radar.svg), the audit estimates in [`audit/calculus/estimates.md`](../audit/calculus/estimates.md), and the earlier attribution comparisons in [`audit/e1/v3_comparisons.json`](../audit/e1/v3_comparisons.json).
- **Not in the repo:** the raw replies, run scripts, DSG states and score files from 30 December. They are in the git-ignored `artifacts/benchmarks_2026-12-30/` folder on the machine that ran them, so these runs cannot yet be reproduced from the repo alone.
