"""Analysis of the laptop pilot of the authored-canon arms.

Fixed before the pilot's results were read (committed while the run was in
progress). The pilot is ``python -m dsg.generate.local`` over 8 stories x 8
chapters with seven arms:

    base:last-chapter  base:full-context  base:dsg-state  base:dsg-hybrid
    base:canon-state   base:canon-hybrid  base:canon-hybrid-repair

The question is whether seeding the graph with the planted canon as AUTHORED
facts (``canon-*``) repairs what the reader-built state lacked: it held about
half the canon and lost more as the prose drifted.

Primary comparison (violation rate, detector v2):

    canon-state - dsg-state          does a seeded state beat the read-back one?

Secondary comparisons, in the same Holm family:

    canon-state - last-chapter       can 8 authored facts stand in for recent prose?
    canon-hybrid - dsg-hybrid        does seeding help once recent prose is present?
    canon-hybrid - last-chapter      does the seeded graph add to recent prose?
    canon-hybrid - full-context      ... or match the whole transcript?
    canon-hybrid-repair - canon-hybrid   does the graph guard help?

The test is an exact paired sign-flip randomization test over stories (all 2^n
sign patterns of the per-story differences, two-sided on the mean); a bootstrap
p-value is anti-conservative at n = 8. Holm over these six within violation rate.
The paired bootstrap percentile interval is reported as a description only.
Eight stories make every interval wide: this is a pilot that sizes the full run,
and it is never pooled with the published runs (different backend, chapter
length and story count). ``canon_capture``, ``on_premise``,
``restatement_rate`` and prompt tokens are reported per arm without tests;
``on_premise`` is read beside every violation rate, as the benchmark requires.

    python -m dsg.eval.pilot --pilot artifacts/generation/local-canon-pilot.json \\
        --out audit/generation/local_canon_pilot.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dsg.eval.multiplicity import ALPHA, _draws, _interval, holm
from dsg.eval.provenance import record as provenance
from dsg.generate.score import score_runs

DETECTOR = "v2"
N_BOOT = 100_000
PRIMARY = ("base:canon-state", "base:dsg-state")
COMPARISONS = (
    PRIMARY,
    ("base:canon-state", "base:last-chapter"),
    ("base:canon-hybrid", "base:dsg-hybrid"),
    ("base:canon-hybrid", "base:last-chapter"),
    ("base:canon-hybrid", "base:full-context"),
    ("base:canon-hybrid-repair", "base:canon-hybrid"),
)
REPORTED = ("violation_rate", "canon_capture", "on_premise", "restatement_rate",
            "prompt_tokens_last")


def by_condition(payload: dict, detector: str = DETECTOR) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for s in score_runs(payload, detector):
        out[s.condition][s.story_id] = s.as_dict()
    return out


def arm_means(scores: dict[str, dict[str, dict]]) -> dict[str, dict[str, float]]:
    return {
        condition: {m: sum(float(r[m]) for r in rows.values()) / len(rows)
                    for m in REPORTED}
        | {"n_stories": len(rows)}
        for condition, rows in scores.items()
    }


def sign_flip_p(delta: list[float] | np.ndarray, exact_up_to: int = 16,
                n_draws: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired randomization p-value for a zero mean difference.

    Under the null each story's difference is as likely to have either sign, so
    the reference distribution is the mean over every sign pattern: exact up to
    ``exact_up_to`` stories, Monte Carlo (with the +1 correction) beyond.
    """
    d = np.asarray(delta, dtype=float)
    observed = abs(d.mean()) - 1e-12
    if len(d) <= exact_up_to:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
        return float((np.abs((signs * d).mean(axis=1)) >= observed).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_draws, len(d)))
    hits = int((np.abs((signs * d).mean(axis=1)) >= observed).sum())
    return (hits + 1) / (n_draws + 1)


def compare(scores: dict[str, dict[str, dict]], n_boot: int = N_BOOT) -> list[dict]:
    rows = []
    for a, b in COMPARISONS:
        if a not in scores or b not in scores:
            continue
        stories = sorted(set(scores[a]) & set(scores[b]))
        xs = [float(scores[a][s]["violation_rate"]) for s in stories]
        ys = [float(scores[b][s]["violation_rate"]) for s in stories]
        delta, means = _draws(xs, ys, n_boot=n_boot)
        lo, hi = _interval(means, ALPHA)
        rows.append({
            "comparison": f"{a}_vs_{b}", "primary": (a, b) == PRIMARY,
            "metric": "violation_rate", "n_stories": len(stories),
            "mean_delta": float(delta.mean()), "ci_bootstrap": [lo, hi],
            "p_raw": sign_flip_p(delta),
            "stories_a_better": int(sum(x < y for x, y in zip(xs, ys, strict=True))),
            "stories_b_better": int(sum(x > y for x, y in zip(xs, ys, strict=True))),
        })
    for row, adjusted in zip(rows, holm([r["p_raw"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
    return rows


def summary_markdown(result: dict) -> str:
    meta = result["meta"]
    lines = [
        "# Authored-canon pilot (laptop, PILOT)",
        "",
        f"{meta['stories']} stories x {meta['chapters']} chapters of about "
        f"{meta['words']} words, {meta['model']} through Ollama, detector "
        f"{result['detector']}. Repairs attempted {meta.get('repairs_attempted', 0)}, "
        f"accepted {meta.get('repairs_accepted', 0)}. Comparisons and family fixed in "
        "`dsg/eval/pilot.py` before the results were read; never pooled with the "
        "published runs.",
        "",
        "| arm | violations ↓ | canon in state | on premise | restated | prompt tokens |",
        "|---|---|---|---|---|---|",
    ]
    for condition, m in result["arms"].items():
        lines.append(
            f"| {condition} | {m['violation_rate']:.3f} | {m['canon_capture']:.3f} | "
            f"{m['on_premise']:.3f} | {m['restatement_rate']:.3f} | "
            f"{m['prompt_tokens_last']:,.0f} |")
    lines += [
        "",
        "| comparison (violation rate) | Δ | bootstrap 95% CI | sign-flip p | Holm p "
        "| a better / b better |",
        "|---|---|---|---|---|---|",
    ]
    for r in result["comparisons"]:
        name = r["comparison"].replace("_vs_", " − ").replace("base:", "")
        if r["primary"]:
            name = f"**{name}** (primary)"
        lines.append(
            f"| {name} | {r['mean_delta']:+.3f} | [{r['ci_bootstrap'][0]:+.3f}, "
            f"{r['ci_bootstrap'][1]:+.3f}] | {r['p_raw']:.3f} | {r['p_holm']:.3f} | "
            f"{r['stories_a_better']} / {r['stories_b_better']} |")
    return "\n".join(lines) + "\n"


def analyse(pilot: Path, n_boot: int = N_BOOT, argv: list[str] | None = None) -> dict:
    payload = json.loads(Path(pilot).read_text(encoding="utf-8"))
    meta = payload["meta"]
    if meta.get("chapters_done", meta["chapters"]) < meta["chapters"]:
        raise SystemExit(f"pilot incomplete: {meta['chapters_done']}/{meta['chapters']} "
                         "chapters; analyse only a finished run")
    scores = by_condition(payload)
    return {
        "provenance": provenance("dsg.eval.pilot", argv, {"bootstrap": 0}, [Path(pilot)]),
        "detector": DETECTOR, "n_boot": n_boot, "alpha": ALPHA,
        "test": "exact paired sign-flip randomization, two-sided on the mean",
        "family": "the six comparisons in dsg.eval.pilot.COMPARISONS, violation rate",
        "meta": {k: meta[k] for k in ("stories", "chapters", "words", "model",
                                      "repairs_attempted", "repairs_accepted")
                 if k in meta},
        "arms": arm_means(scores),
        "comparisons": compare(scores, n_boot),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dsg.eval.pilot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilot", default="artifacts/generation/local-canon-pilot.json")
    p.add_argument("--out", default="audit/generation/local_canon_pilot.json")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    args = p.parse_args(argv)
    result = analyse(Path(args.pilot), args.n_boot, argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(summary_markdown(result), encoding="utf-8")
    print(f"wrote {out} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
