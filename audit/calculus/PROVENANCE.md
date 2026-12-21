# Provenance of the calculus labels

Who wrote which label, as the files and the git history show it. No label has
been changed to produce this note.

## The two files

| file | rows | `labeller` column |
|---|---|---|
| `annotators/annotator_01.csv` | 150 | CB 134, SK 16 |
| `annotators/annotator_02.csv` | 150 | SK 150 |

The detector files are clean: `annotator_01` is CB on all 351 rows and
`annotator_02` is SK on all 348.

## How SK labels came to be in `annotator_01.csv`

Commit `ec3ac35` (Sidharth-NK, 2026-11-21) wrote 18 calculus labels into
`annotator_01.csv`, all marked `SK`. CB then labelled the rest of the file
(`57c92f0`, `eacd16e` and `08f3f48`, 2026-11-23), and in doing so relabelled two
of the 18 (C0016 and C0107), which now read `CB`. The other 16 still read `SK`:

C0012, C0028, C0034, C0040, C0043, C0095, C0109, C0112, C0127, C0184, C0185,
C0190, C0207, C0223, C0229, C0236

## What it changes

**Agreement.** Four of the 16 are double-annotated rows, and their second label
in `annotator_02.csv` is also SK's: C0040, C0184, C0207 and C0229. Those four
pairs are one person labelling a row twice, so they are not inter-annotator
pairs. `dsg.eval.audit_analysis agreement` finds them from the `labeller`
columns, leaves them out of the headline agreement (46 pairs, not 50) and reports
them separately as intra-annotator agreement in `agreement.json`. SK agreed with
themself on two of the four (C0184, C0207).

**Estimates.** Nothing. Each row's label enters the estimates once, whoever wrote
it, and the four overlap rows go through adjudication like any other
disagreement. The other 12 rows are single-annotated, and a label is a label.

**What a reader should be told.** The calculus agreement rests on 46 pairs, and
the 150-row `annotator_01` file is not a single person's work: 16 of its rows are
the second annotator's.
