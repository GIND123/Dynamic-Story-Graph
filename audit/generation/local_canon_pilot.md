# Authored-canon pilot (laptop, PILOT)

8 stories x 8 chapters of about 500 words, qwen2.5:3b-instruct through Ollama, detector v2. Repairs attempted 9, accepted 4. Comparisons and family fixed in `dsg/eval/pilot.py` before the results were read; never pooled with the published runs.

| arm | violations ↓ | canon in state | on premise | restated | prompt tokens |
|---|---|---|---|---|---|
| base:last-chapter | 0.016 | 0.000 | 1.000 | 0.406 | 1,031 |
| base:full-context | 0.078 | 0.000 | 1.000 | 0.391 | 4,781 |
| base:dsg-state | 0.125 | 0.266 | 1.000 | 0.391 | 365 |
| base:dsg-hybrid | 0.125 | 0.297 | 1.000 | 0.375 | 1,164 |
| base:canon-state | 0.078 | 1.000 | 1.000 | 0.688 | 366 |
| base:canon-hybrid | 0.078 | 1.000 | 1.000 | 0.484 | 1,269 |
| base:canon-hybrid-repair | 0.094 | 1.000 | 1.000 | 0.516 | 1,278 |

| comparison (violation rate) | Δ | bootstrap 95% CI | sign-flip p | Holm p | a better / b better |
|---|---|---|---|---|---|
| **canon-state − dsg-state** (primary) | -0.047 | [-0.141, +0.062] | 0.594 | 1.000 | 5 / 2 |
| canon-state − last-chapter | +0.062 | [+0.016, +0.125] | 0.250 | 1.000 | 0 / 3 |
| canon-hybrid − dsg-hybrid | -0.047 | [-0.125, +0.031] | 0.531 | 1.000 | 4 / 2 |
| canon-hybrid − last-chapter | +0.062 | [+0.000, +0.156] | 0.500 | 1.000 | 0 / 2 |
| canon-hybrid − full-context | +0.000 | [-0.094, +0.109] | 1.000 | 1.000 | 4 / 2 |
| canon-hybrid-repair − canon-hybrid | +0.016 | [-0.031, +0.062] | 1.000 | 1.000 | 1 / 2 |
