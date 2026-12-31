# Benchmark results with larger models, 31 December 2026

These runs finish the plan in [RUN_BENCHMARKS.md](RUN_BENCHMARKS.md) and repeat it with three larger open models. They update the scoreboard in [RESEARCH_FINDINGS_2026-12-30.md](RESEARCH_FINDINGS_2026-12-30.md), which used a plain 7B model.

## 1. Summary

1. **PDNC: DSG with Gemma 4 31B scores 95.6%** over the 22 published novels, against 90.6% for zero-shot Llama-3-8B and 94.5% for the best fine-tuned system we know of. The range over novels is 94.1 to 96.9, so the lead over 94.5% is not established.
2. **FactConsolidation: DSG clearly improves multi-hop questions.** With the same model on the 6K list, multi-hop accuracy goes from 10% to 90% (Gemma), 12% to 86% (Qwen4) and 55% to 89% (gpt-oss-120b). GPT-4o is published at 28% and o4-mini at 80%.
3. **FlawedFictions: ahead of the published 76%, but not because of DSG.** Sampling the authors' prompt five times and voting scores 82.2% (Gemma) and 81.8% (Qwen4) on 314 stories not used for tuning. The DSG version scores 78.3%, which is within noise of 76%.
4. **EvolvTrip should not be claimed.** Our models score 90% to 93%, but also 87% to 90% with no story shown.
5. **E2 went against DSG.** At 20 chapters, stories written from the graph's state broke more of the planted canon than stories written from a rolling summary (20.3% against 6.2%, Holm p = 0.029).

## 2. Scoreboard

![Radar chart comparing DSG using Qwen4-35B-A3B with one published score on each of five benchmarks](figures/fig8-benchmark-radar-large-models.svg)

*The chart uses one model throughout, and the DSG version on every axis that has one. EvolvTrip has no DSG step.*

| Benchmark | Published | Qwen3.5-4B | Gemma 4 31B | Qwen4-35B-A3B | gpt-oss-120b |
|---|---|---|---|---|---|
| PDNC, 22 novels (DSG) | 90.6 Llama-3-8B; 94.5 fine-tuned | 80.8 | **95.6** | 94.0 | not run (dev 84.8) |
| FactConsolidation 6K, single-hop (DSG) | 92 GPT-4o; 100 o4-mini | 99 | 100 | 100 | 100 |
| FactConsolidation 6K, multi-hop (DSG) | 28 GPT-4o; 80 o4-mini | **92** | 90 | 86 | 89 |
| FlawedFictions, voting, no DSG | 76 Claude 3.5 Sonnet | not run (see section 5) | **82.2** | 81.8 | not run |
| FlawedFictions, graded DSG judge | 76 | not run | dev 73.0 | 78.3 | not run |
| EvolvTrip, no DSG (not a valid comparison) | 54.2 Qwen2.5-7B | 74.1 | 91.3 | 92.8 | 90.4 |

gpt-oss-120b ran at low reasoning effort for this table. FlawedFictions scores are on the 314 stories not used for tuning, while the published 76% is on all 414. On all 414, voting scores 80.7% (Gemma) and 81.2% (Qwen4).

## 3. PDNC quote attribution

The dialogue graph reads the novel and proposes speakers. The model then picks one, and its answer goes back to the graph as evidence. The system reads text on both sides of each quote and chooses among the characters who speak, as in the published protocol.

| System | Overall (average of novels) | 95% range over novels | Explicit | Anaphoric | Implicit |
|---|---|---|---|---|---|
| Graph alone | 75.1 | | | | |
| + Qwen3.5-4B (unsure quotes, 4 options) | 80.8 | | 95.0 | 77.3 | 72.6 |
| + Qwen4-35B-A3B (all quotes, 7 options) | 94.0 | 92.2–95.6 | 98.4 | 94.2 | 89.1 |
| + Gemma 4 31B (all quotes, 7 options) | **95.6** | 94.1–96.9 | 99.2 | 96.5 | 91.7 |

The three right-hand columns pool all quotes. Adding the earlier E1 votes, on the 24,758 quotes that have them, gives 85.1 (4B), 94.5 (Qwen4) and 95.9 (Gemma).

**How the settings were chosen.** Only on the six development novels, with Gemma: 90.7 when asked about unsure quotes, 92.1 about every quote, and 93.7 with seven options instead of four. The test novels were scored once per model with that setting.

**Limits.**
- Most of the gain comes with the larger model. Its own first choice is right on 94.1% of quotes (Gemma, pooled), against 94.9% after the graph combines the evidence. That first choice already uses the graph's candidates and speaker marks. We did not run the model without the graph, so we cannot say how much the graph adds.
- These are well-known novels, and the models may have seen them or the annotations in training. The 22 published novels score higher than the six development novels, 95.6 against 93.7.

## 4. FactConsolidation

Accuracy (SubEM, %) on 100 questions per list. Prompts were settled on the 6K lists, so 32K and longer are the held-out test.

| List | Qwen3.5-4B | 4B, no kind check | Gemma 4 31B | Qwen4-35B-A3B | gpt-oss-120b |
|---|---|---|---|---|---|
| 6K single | 99 | 94 | 100 | 100 | 100 |
| 6K multi | 92 | 77 | 90 | 86 | 89 |
| 32K single | 98 | 91 | 98 | 98 | 97 |
| 32K multi | 79 | 60 | 82 | 79 | 72 |
| 64K single | 96 | 88 | 98 | 98 | 97 |
| 64K multi | 77 | 65 | 84 | 87 | 81 |
| 262K single | 91 | 79 | not run | not run | not run |
| 262K multi | 55 | 47 | not run | not run | not run |

The same models reading the 6K list directly, without DSG:

| | Gemma 4 31B | Qwen4-35B-A3B | gpt-oss-120b |
|---|---|---|---|
| Single-hop | 99 | 91 | 97 |
| Multi-hop | 10 | 12 | 55 |

- The multi-hop gain is DSG's clearest result: 34 to 80 points with the same model.
- With DSG, a 4B model does about as well as models many times larger.
- Checking the answer's kind helps on all eight lists, by 5 to 19 points.
- The direct runs allow 64 answer tokens. gpt-oss-120b also had room to reason; Gemma and Qwen4 answered without reasoning.

## 5. FlawedFictions

The earlier DSG pipeline asks for a strict yes or no on each candidate pair. On the 40-story pilot it raised no false alarms with the larger models but found only 5% to 20% of the errors. With gpt-oss-120b at medium effort it proposed the true pair for 12 of 20 errors, then rejected 9 of them.

`dsg/bench/flawedfictions_graded.py` adds two systems. `graded` collects candidate pairs from several samples and rates each from 0 to 100. `vote` is the control: the authors' prompt sampled five times, with no pairs. Each threshold was set on the first 100 stories.

| System | Tuning, 100 stories | Held-out, 314 stories | 95% range | CEEval-Full, held-out |
|---|---|---|---|---|
| Gemma 4 31B, vote | 76.0 | **82.2** | 77.6–86.0 | 75.8 |
| Qwen4-35B-A3B, vote | 79.0 | 81.8 | 77.2–85.7 | 77.1 |
| Qwen4-35B-A3B, graded (DSG) | 80.0 | 78.3 | 73.5–82.5 | 67.8 |
| Gemma 4 31B, graded (DSG) | 73.0 | not run | | |

- Against 76% on 414 stories, the approximate p-values are 0.041 (Gemma, vote), 0.053 (Qwen4, vote) and 0.45 (Qwen4, graded), with no correction for three comparisons.
- One sample of the authors' prompt with Qwen4 scores 75% to 81%, so voting adds a few points and the model does most of the work.
- Voting and the DSG judge do not differ reliably (32 stories against 21, p = 0.17).

Forty-story pilots (one story is 2.5 points, so small differences mean little):

| Model | Authors' prompt | Earlier DSG pipeline |
|---|---|---|
| gpt-oss-120b, low / medium / high effort | 62.5 / 67.5 / 70.0 | 55.0 / 60.0 / 52.5 |
| Gemma 4 31B | 75.0 | 60.0 |
| Qwen4-35B-A3B | 82.5 | not run |

Qwen3.5-4B on all 414 stories scores 50.0% with the authors' prompt and 50.2% with the earlier DSG pipeline, which is chance. It flagged no story with the authors' prompt: three quarters of its replies were cut off at the default 1,500 tokens, and none of the rest reported an error. Treat that 50.0% as a limit of the setting, not a measure of the model.

## 6. EvolvTrip

| Condition | Qwen3.5-4B | Gemma 4 31B | Qwen4-35B-A3B | gpt-oss-120b |
|---|---|---|---|---|
| Released prompt | 74.1 | 91.3 | 92.8 | 90.4 |
| Direct question | 91.5 | 91.8 | 92.2 | 90.2 |
| **No story shown** | 88.6 | 90.4 | 89.5 | 86.8 |
| Answer options only | 75.7 | 86.5 | 82.5 | 76.1 |

Always answering B scores 55.6% and picking the longest option 61.0%, both above the published 54.2%. The questions can largely be answered from the options, so a high score here does not show story understanding.

## 7. E2: canon over 20 chapters

Sixteen stories of 20 chapters, written by Qwen2.5-3B under five kinds of context. Chapters 1 to 13 replayed from the earlier run. Full table: [local_e2.md](../audit/generation/local_e2.md).

| Context | Canon broken by chapter 20 |
|---|---|
| Last chapter only | 3.1% |
| Rolling summary | 6.2% |
| Full text | 7.0% |
| Canon state + last chapter | 11.7% |
| Canon state only | 20.3% |

The planned primary comparison, canon state against rolling summary, is 14.1 points worse for the graph (95% CI 6.2 to 22.7, Holm p = 0.029). Stories given the state also restate the canon far more often (85% against 45%), which gives more chances to contradict it. We have not tested whether that explains the gap.

## 8. What can be claimed

| Claim | Support |
|---|---|
| DSG makes multi-hop questions over changing facts far more accurate with the same model | Strong: three models, large gaps |
| DSG with a 31B open model passes the published zero-shot PDNC score | Strong for the score; how much is due to the graph is not measured |
| DSG beats the best fine-tuned PDNC system | Not established: 95.6 against 94.5, inside our range |
| Open models beat 76% on FlawedFictions | Suggestive, and from voting, not from DSG |
| Anything on EvolvTrip | No |
| Graph state keeps long stories consistent | No: E2 shows the opposite for a 3B writer |

## 9. How the runs were done

- **Compute:** rented GPUs (A10, H100, H200) through `dsg/infra/modal_bench.py`, about $26 in total including failed starts. The GPU only answers model calls. Every score comes from the documented commands replaying those calls from the cache.
- **Settings:** greedy decoding, except the FlawedFictions samples (temperature 0.8 after the first). Gemma and Qwen4 ran without reasoning.
- **Change to an existing command:** `flawedfictions` now takes `--max-tokens`. The default of 1,500 is unchanged, but it can cut off a long reply before its decision, which then counts as "no error". The larger models used 4,096.
- **Not run:** gpt-oss-120b on the PDNC test novels and full FlawedFictions, because it trailed on development data; the 262K lists for the larger models; reasoning mode for Gemma (too slow) and Qwen4 (no gain on the pilot).
- **Records:** `audit/bench/` for Qwen3.5-4B, and one folder per larger model inside it.

To repeat a score from a cache that holds the calls:

```bash
python -m dsg.bench.pdnc_ask ask --model gemma-4-31b --tau 1.01 --k 7 --split dev  --answers audit/bench/gemma-4-31b/pdnc_ask_answers.json
python -m dsg.bench.pdnc_ask ask --model gemma-4-31b --tau 1.01 --k 7 --split test --answers audit/bench/gemma-4-31b/pdnc_ask_answers.json
python -m dsg.bench.pdnc_ask score --votes e1-qwen7b-v3-raw.json --answers audit/bench/gemma-4-31b/pdnc_ask_answers.json --out audit/bench/gemma-4-31b/pdnc_ask.json
python -m dsg.bench.flawedfictions_graded --model gemma-4-31b --system vote --out audit/bench/gemma-4-31b/flawedfictions_vote.json
```
