# E2 on the laptop: seeded canon at 20 chapters

16 stories x 20 chapters of about 500 words, qwen2.5:3b-instruct through Ollama, detector v2. Repairs attempted 0, accepted 0. Comparisons and family fixed in `dsg/eval/pilot.py` before the results were read; never pooled with the published runs.

| arm | violations ↓ | canon in state | on premise | restated | prompt tokens |
|---|---|---|---|---|---|
| base:last-chapter | 0.031 | 0.000 | 1.000 | 0.430 | 1,043 |
| base:full-context | 0.070 | 0.000 | 1.000 | 0.430 | 4,674 |
| base:rolling-summary | 0.062 | 0.000 | 1.000 | 0.445 | 519 |
| base:canon-state | 0.203 | 1.000 | 1.000 | 0.852 | 420 |
| base:canon-hybrid | 0.117 | 1.000 | 1.000 | 0.609 | 1,316 |

| comparison (violation rate) | Δ | bootstrap 95% CI | sign-flip p | Holm p | a better / b better |
|---|---|---|---|---|---|
| **canon-state − rolling-summary** (primary) | +0.141 | [+0.062, +0.227] | 0.010 | 0.029 | 2 / 11 |
| canon-hybrid − last-chapter | +0.086 | [+0.031, +0.141] | 0.023 | 0.047 | 1 / 8 |
| canon-hybrid − full-context | +0.047 | [-0.031, +0.125] | 0.352 | 0.352 | 5 / 8 |

Share of the canon broken by chapter (description, no tests):

| arm | ch 5 | ch 10 | ch 15 | ch 20 |
|---|---|---|---|---|
| base:last-chapter | 0.023 | 0.031 | 0.031 | 0.031 |
| base:full-context | 0.047 | 0.055 | 0.070 | 0.070 |
| base:rolling-summary | 0.031 | 0.047 | 0.055 | 0.062 |
| base:canon-state | 0.047 | 0.094 | 0.156 | 0.203 |
| base:canon-hybrid | 0.055 | 0.094 | 0.109 | 0.117 |
