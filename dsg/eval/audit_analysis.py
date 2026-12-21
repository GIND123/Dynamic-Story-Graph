"""Estimates from the audit labels, exactly as ``audit/ANALYSIS_PLAN.md`` fixes them.

Two commands, run in the plan's order.

``agreement``
    Agreement on the double-annotated rows, from the two annotators'
    independent labels, overall and per stratum: observed agreement, Cohen's
    kappa, specific agreement per category, Gwet's AC1 and the confusion table.
    Written once to ``agreement.json`` and then frozen: a later run whose
    original labels differ from the frozen ones is refused, so nothing done in
    adjudication can move agreement. A pair whose two labels the ``labeller``
    column attributes to one person is not an inter-annotator pair; it is
    reported apart, as intra-annotator agreement, and left out of the headline.

``estimates``
    Stratum-weighted estimates from the final labels: the adjudicated label on
    an overlap row, the shared label where the two agreed, the single label
    elsewhere. Each sampled row stands for ``stratum_population`` divided by the
    number of rows in its stratum with a definite label, so a row left out as
    ``unsure`` is spread over its stratum rather than dropped from the total.
    Every estimate carries a stratified-bootstrap interval and the plan's
    sensitivity bound, with ``unsure`` rows counted both ways. While any
    disagreement is unadjudicated it counts as ``unsure`` and the output is
    marked provisional.

Estimates are given on all rows and on each half of the grouped dev/test split
(detector: by premise content; calculus: by novel). The plan reports on test.

    python -m dsg.eval.audit_analysis agreement --sheet audit/detector
    python -m dsg.eval.audit_analysis estimates --sheet audit/detector \\
        --generation artifacts/hub/generation
    python -m dsg.eval.audit_analysis agreement --sheet audit/calculus
    python -m dsg.eval.audit_analysis estimates --sheet audit/calculus
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsg.eval.agreement import EXCLUDED, agreement, grouped_split, premise_fingerprint
from dsg.eval.labels import ADJ, NOT_ASKED, SCHEMAS, SEED, decision_columns, schema_of
from dsg.eval.provenance import record as provenance
from dsg.generate.canon import DETECTOR_VERSIONS, CanonFact

N_BOOT = 2000
BOOT_SEED = 0
ALPHA = 0.05
DEV_FRACTION = 0.5
UNSURE = "unsure"

# Columns of ``sheet.csv`` that agreement is broken down by, besides the stratum.
AGREEMENT_BY = {
    "detector": ("item_type", "stratum"),
    "calculus": ("rule", "corpus", "stratum"),
}


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _norm(value: str | None) -> str:
    return (value or "").strip().lower()


def _person(value: str | None) -> str:
    return "".join((value or "").split()).upper()


def _merged(sheet_dir: Path) -> list[dict]:
    path = sheet_dir / "labels_merged.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run "
                         f"`python -m dsg.eval.labels merge --sheet {sheet_dir.as_posix()}` first")
    return _read(path)


# ---------------------------------------------------------------- agreement


def same_person(row: dict) -> bool:
    """Both labels of an overlap row came from one person."""
    a, b = _person(row.get("labeller")), _person(row.get("labeller_b"))
    return bool(a) and a == b


def _confusion(a: list[str], b: list[str]) -> dict[str, int]:
    pairs = Counter(f"{x}|{y}" for x, y in zip(a, b, strict=True)
                    if x not in EXCLUDED and y not in EXCLUDED)
    return dict(sorted(pairs.items()))


def _agree(rows: list[dict], label: str, sheet: dict[str, dict], by: tuple[str, ...]) -> dict:
    a = [_norm(r[label]) for r in rows]
    b = [_norm(r[f"{label}_b"]) for r in rows]
    out = {"all": {**agreement(a, b), "confusion": _confusion(a, b)}}
    for col in by:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            groups[sheet[r["item_id"]].get(col) or "(none)"].append(i)
        out[f"by_{col}"] = {g: agreement([a[i] for i in ix], [b[i] for i in ix])
                            for g, ix in sorted(groups.items())}
    return out


def original_labels(merged: list[dict], decisions: list[str]) -> list[dict]:
    """The two annotators' independent labels: all agreement is computed from."""
    keep = ["item_id", "annotator_a", "annotator_b", "labeller", "labeller_b",
            *decisions, *(f"{c}_b" for c in decisions)]
    return [{k: r.get(k, "") for k in keep} for r in merged if r.get("annotator_b")]


def _labels_hash(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def agreement_report(sheet_dir: Path) -> dict:
    merged = _merged(sheet_dir)
    sheet = {r["item_id"]: r for r in _read(sheet_dir / "sheet.csv")}
    kind = schema_of(list(merged[0]))
    decisions = decision_columns(SCHEMAS[kind])
    pairs = [r for r in merged if r.get("annotator_b")]
    inter = [r for r in pairs if not same_person(r)]
    same = [r for r in pairs if same_person(r)]
    return {
        "sheet": kind,
        "frozen_labels_sha256": _labels_hash(original_labels(merged, decisions)),
        "double_annotated": len(pairs),
        "inter_annotator_pairs": len(inter),
        "same_person_pairs": sorted(r["item_id"] for r in same),
        "note": ("Computed from the two independent labels before adjudication and "
                 "frozen. Same-person pairs (both labels from one labeller) are "
                 "intra-annotator agreement, not inter-annotator, and are reported apart."),
        "labels": {
            c: {"inter_annotator": _agree(inter, c, sheet, AGREEMENT_BY[kind]),
                "same_person": _agree(same, c, sheet, ()) if same else None}
            for c in decisions
        },
    }


def freeze_agreement(sheet_dir: Path, argv: list[str] | None = None) -> tuple[dict, bool]:
    """Write ``agreement.json`` once. Returns (report, written)."""
    path = sheet_dir / "agreement.json"
    report = agreement_report(sheet_dir)
    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen["frozen_labels_sha256"] != report["frozen_labels_sha256"]:
            raise SystemExit(
                f"{path.as_posix()} is frozen, and the original overlap labels have changed "
                "since it was written. Agreement is computed once, before adjudication "
                "(audit/ANALYSIS_PLAN.md); restore the labels or explain the change "
                "before removing the frozen file."
            )
        return frozen, False
    report["provenance"] = provenance(
        "dsg.eval.audit_analysis", argv, {},
        [sheet_dir / "sheet.csv", *sorted((sheet_dir / "annotators").glob("annotator_*.csv"))],
    )
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report, True


# ---------------------------------------------------------------- final labels


def final_labels(merged: list[dict], decisions: list[str]) -> tuple[dict[str, dict], dict]:
    """Per item, the label that enters the estimates, and pending counts per label.

    An overlap disagreement not yet adjudicated is ``unsure`` (plan, rule 5), so
    it falls into the sensitivity bound rather than the estimate.
    """
    final: dict[str, dict] = {}
    pending: Counter = Counter()
    for r in merged:
        out = {}
        for c in decisions:
            adj = (r.get(c + ADJ) or "").strip()
            if not r.get("annotator_b") or adj == NOT_ASKED:
                out[c] = _norm(r[c])
            elif adj:
                out[c] = _norm(adj)
            else:
                out[c] = UNSURE
                pending[c] += 1
        final[r["item_id"]] = out
    return final, dict(pending)


# ---------------------------------------------------------------- weighted estimates


class Design:
    """A stratified sample: each row's stratum and that stratum's population.

    Each row stands for ``population / definite rows`` of its stratum. Many
    sampling strata hold one or two rows, which carry no within-stratum
    variance, so the bootstrap resamples within coarser *variance strata*
    fixed in advance (collapsed strata: conservative), keeping every row's
    weight. Replicates are drawn once, so every estimate on a design shares them.
    """

    def __init__(self, strata: list[str], populations: list[float],
                 variance_strata: list[str] | None = None,
                 n_boot: int = N_BOOT, seed: int = BOOT_SEED):
        self.keys = sorted(set(strata))
        code = {k: i for i, k in enumerate(self.keys)}
        self.s = np.array([code[x] for x in strata], dtype=int)
        self.k = len(self.keys)
        self.population = np.zeros(self.k)
        for i, n in zip(self.s, populations, strict=True):
            self.population[i] = float(n)
        n_rows = len(strata)
        self.identity = np.arange(n_rows)[None, :]
        groups = variance_strata if variance_strata is not None else strata
        rng = np.random.default_rng(seed)
        self.boot = np.empty((n_boot, n_rows), dtype=int)
        for g in sorted(set(groups)):
            ix = np.flatnonzero(np.array([x == g for x in groups]))
            self.boot[:, ix] = ix[rng.integers(0, len(ix), (n_boot, len(ix)))]

    def weights(self, y: np.ndarray) -> np.ndarray:
        """Inverse inclusion weights over rows with a definite outcome (not NaN)."""
        sure = ~np.isnan(y)
        counts = np.bincount(self.s[sure], minlength=self.k)
        w = np.zeros(len(y))
        w[sure] = self.population[self.s[sure]] / counts[self.s[sure]]
        return w


# An estimator maps (outcomes, weights, row indices), each shaped (replicates,
# rows), to one value per replicate, NaN where it is undefined.
Estimator = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def proportion(domain: np.ndarray) -> Estimator:
    """Weighted share of the domain's rows whose outcome is 1 (precision, rates)."""
    def f(yv: np.ndarray, w: np.ndarray, idx: np.ndarray) -> np.ndarray:
        d = domain[idx]
        den = (w * d).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, (w * yv * d).sum(1) / den, np.nan)
    return f


def recall(hits: np.ndarray, misses: np.ndarray) -> Estimator:
    """Weighted positives among flagged rows over positives among all rows."""
    def f(yv: np.ndarray, w: np.ndarray, idx: np.ndarray) -> np.ndarray:
        tp = (w * yv * hits[idx]).sum(1)
        fn = (w * yv * misses[idx]).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(tp + fn > 0, tp / (tp + fn), np.nan)
    return f


@dataclass(frozen=True)
class Spec:
    """One estimate: what it computes, over which rows, and how to bound it."""

    estimator: Estimator
    domain: np.ndarray          # rows the estimate reads
    fills: tuple                # outcome given to unsure rows, at each end of the bound


def _value(design: Design, y: np.ndarray, f: Estimator, idx: np.ndarray) -> np.ndarray:
    return f(np.nan_to_num(y[idx]), design.weights(y)[idx], idx)


def _num(x: float) -> float | None:
    return None if np.isnan(x) else round(float(x), 6)


def run_estimate(design: Design, y: np.ndarray, spec: Spec) -> dict:
    point = _value(design, y, spec.estimator, design.identity)[0]
    boot = _value(design, y, spec.estimator, design.boot)
    boot = boot[~np.isnan(boot)]
    ends = []
    for fill in spec.fills:
        filled = np.where(np.isnan(y), fill, y)
        ends.append(_value(design, filled, spec.estimator, design.identity)[0])
    unsure = np.isnan(y) & spec.domain
    ci = np.quantile(boot, [ALPHA / 2, 1 - ALPHA / 2]) if len(boot) else [np.nan, np.nan]
    bound = [_num(e) for e in ends]
    return {
        "estimate": _num(point),
        "ci95": [_num(ci[0]), _num(ci[1])],
        "unsure_both_ways": bound if None in bound else sorted(bound),
        "n_rows": int(spec.domain.sum()),
        "n_unsure": int(unsure.sum()),
        "unsure_by_stratum": dict(sorted(Counter(
            design.keys[s] for s in design.s[unsure]).items())),
    }


def _outcome(values: list[str], positive: Callable[[str], bool]) -> np.ndarray:
    return np.array([np.nan if v == UNSURE else float(positive(v)) for v in values])


def _mask(items: list[dict], pred: Callable[[dict], bool]) -> np.ndarray:
    return np.array([bool(pred(r)) for r in items])


def _eq(items: list[dict], col: str, value: str) -> np.ndarray:
    return np.array([r[col] == value for r in items])


# ---------------------------------------------------------------- detector


def detector_splits(rows: list[dict], generation_dir: Path) -> dict[str, str]:
    """Item -> dev/test, grouped by premise content (plan: Splits)."""
    if not generation_dir.exists():
        raise SystemExit(
            f"{generation_dir.as_posix()} is missing: the detector split groups rows by "
            "premise, which needs the generation runs (generation/*.json in the Hub "
            "artifact repo, dsg.hub.ARTIFACT_REPO).")
    fp: dict[tuple[str, str], str] = {}
    for run in sorted({r["run"] for r in rows}):
        payload = json.loads((generation_dir / f"{run}.json").read_text(encoding="utf-8"))
        for p in payload["premises"]:
            fp[(run, p["story_id"])] = premise_fingerprint(p)
    groups = {r["item_id"]: fp[(r["run"], r["story"])] for r in rows}
    return grouped_split(groups, DEV_FRACTION, SEED)


def detector_estimates(sheet_rows: list[dict], final: dict[str, dict],
                       split: dict[str, str]) -> dict[str, dict]:
    main = [r for r in sheet_rows if r["stratum"]]
    out: dict[str, dict] = {}
    for part in ("all", "dev", "test"):
        def keep(r: dict, part: str = part) -> bool:
            return part == "all" or split[r["item_id"]] == part
        out[part] = {
            **_violation_block(main, final, keep),
            **_restatement_block(main, final, keep),
            **_bound_block(sheet_rows, final, keep),
            **_passage_block(main, final, keep),
        }
    return out


_MARKS = re.compile(r"\[\[|\]\]|<<|>>")


def passage(row: dict) -> str:
    """The text the annotator judged, without the highlight marks."""
    return _MARKS.sub("", row["context"]).strip(". ")


def passage_decisions(row: dict) -> dict[str, bool]:
    """Each detector version's call on the passage the annotator judged."""
    fact = CanonFact(row["fact_id"], row["subject"], row["kind"], row["true_value"], "")
    text = passage(row)
    out = {}
    for version in DETECTOR_VERSIONS:
        out[f"{version}_violation"] = fact.check(text, version)[0]
        out[f"{version}_restated"] = fact.mentioned(text, version)
    return out


def _passage_block(main: list[dict], final: dict, keep) -> dict:
    """v1 and v2 on equal footing: each applied to the passage the annotator
    judged and scored against that passage's label. A flagged row's label is
    about the marked word, so a version that flags the passage for another word
    is scored against a label that did not consider it (conservative for both)."""
    block: dict[str, dict] = {}
    calls = {r["item_id"]: passage_decisions(r) for r in main}
    for label, types, what in (
        ("real_violation", ("flagged_violation", "unflagged_mention"), "violation"),
        ("real_restatement", ("flagged_restatement", "unflagged_mention"), "restated"),
    ):
        items = [r for r in main if r["item_type"] in types]
        design = _detector_design(items)
        y = _outcome([final[r["item_id"]][label] for r in items], lambda v: v == "yes")
        here = _mask(items, keep)
        name = "violation" if what == "violation" else "restatement"
        for version in DETECTOR_VERSIONS:
            flag = np.array([calls[r["item_id"]][f"{version}_{what}"] for r in items])
            hits, misses = flag & here, ~flag & here
            if hits.any():
                block[f"passage|{version}_{name}_precision"] = run_estimate(
                    design, y, Spec(proportion(hits), hits, (0.0, 1.0)))
            block[f"passage|{version}_{name}_recall"] = run_estimate(
                design, y, Spec(recall(hits, misses), here,
                                (np.where(hits, 0.0, 1.0), np.where(hits, 1.0, 0.0))))
            if what == "violation":
                for kind in sorted({r["kind"] for r in items}):
                    k = _eq(items, "kind", kind)
                    if (hits & k).any():
                        block[f"passage|{version}_{name}_precision|kind={kind}"] = run_estimate(
                            design, y, Spec(proportion(hits & k), hits & k, (0.0, 1.0)))
    return block


def _detector_design(items: list[dict]) -> Design:
    """Sampling strata as drawn; variance strata by item type and kind (the
    random unflagged partition is its own)."""
    def var(r: dict) -> str:
        if r["item_type"] == "unflagged_mention" and r.get("recall_stratum") == "random":
            return "unflagged_mention|random"
        return f"{r['item_type']}|{r['kind']}"
    return Design([f"{r['item_type']}|{r['stratum']}" for r in items],
                  [float(r["stratum_population"]) for r in items],
                  [var(r) for r in items])


def _violation_block(main: list[dict], final: dict, keep) -> dict:
    items = [r for r in main if r["item_type"] in ("flagged_violation", "unflagged_mention")]
    design = _detector_design(items)
    y = _outcome([final[r["item_id"]]["real_violation"] for r in items], lambda v: v == "yes")
    flagged = _mask(items, lambda r: r["item_type"] == "flagged_violation" and keep(r))
    missed = _mask(items, lambda r: r["item_type"] == "unflagged_mention" and keep(r))
    block: dict[str, dict] = {}

    def prop(name: str, domain: np.ndarray) -> None:
        if domain.any():
            block[name] = run_estimate(design, y, Spec(proportion(domain), domain, (0.0, 1.0)))

    def rec(name: str, hits: np.ndarray, misses: np.ndarray) -> None:
        if hits.any() or misses.any():
            # Lowest recall: unsure flags not real, unsure misses real; highest: the reverse.
            low = np.where(hits, 0.0, 1.0)
            high = np.where(hits, 1.0, 0.0)
            block[name] = run_estimate(design, y, Spec(recall(hits, misses), hits | misses,
                                                       (low, high)))

    prop("violation_precision", flagged)
    rec("violation_recall", flagged, missed)
    prop("violation_rate_in_unflagged_mentions", missed)
    for col in ("condition", "kind", "run"):
        for v in sorted({r[col] for r in items if r["item_type"] == "flagged_violation"}):
            prop(f"violation_precision|{col}={v}", flagged & _eq(items, col, v))
    for v in sorted({r["kind"] for r in items}):
        k = _eq(items, "kind", v)
        rec(f"violation_recall|kind={v}", flagged & k, missed & k)
    cued = _mask(items, lambda r: r.get("recall_stratum") != "random")
    prop("violation_rate_in_unflagged_mentions|cued", missed & cued)
    prop("violation_rate_in_unflagged_mentions|random", missed & ~cued)
    return block


def _restatement_block(main: list[dict], final: dict, keep) -> dict:
    items = [r for r in main if r["item_type"] in ("flagged_restatement", "unflagged_mention")]
    design = _detector_design(items)
    y = _outcome([final[r["item_id"]]["real_restatement"] for r in items], lambda v: v == "yes")
    flagged = _mask(items, lambda r: r["item_type"] == "flagged_restatement" and keep(r))
    # A mention in a chapter where v1 found the restatement elsewhere is not a miss.
    missed = _mask(items, lambda r: r["item_type"] == "unflagged_mention" and keep(r)
                   and r.get("v1_restated_in_chapter") == "no")
    block: dict[str, dict] = {}
    if flagged.any():
        block["restatement_precision"] = run_estimate(
            design, y, Spec(proportion(flagged), flagged, (0.0, 1.0)))
        for v in sorted({r["condition"] for r in items if r["item_type"] == "flagged_restatement"}):
            d = flagged & _eq(items, "condition", v)
            if d.any():
                block[f"restatement_precision|condition={v}"] = run_estimate(
                    design, y, Spec(proportion(d), d, (0.0, 1.0)))
    if flagged.any() or missed.any():
        block["restatement_recall"] = run_estimate(
            design, y, Spec(recall(flagged, missed), flagged | missed,
                            (np.where(flagged, 0.0, 1.0), np.where(flagged, 1.0, 0.0))))
    return block


def _bound_block(sheet_rows: list[dict], final: dict, keep) -> dict:
    """Of the other-subject-value flags removed by the bound, the share that are
    real violations, per targeted run and condition (bound design weights only)."""
    items = [r for r in sheet_rows if r["bound_stratum"]]
    if not items:
        return {}
    design = Design([r["bound_stratum"] for r in items],
                    [float(r["bound_stratum_population"]) for r in items])
    y = _outcome([final[r["item_id"]]["real_violation"] for r in items], lambda v: v == "yes")
    block = {}
    for stratum in design.keys:
        d = _mask(items, lambda r, s=stratum: r["bound_stratum"] == s and keep(r))
        if d.any():
            est = run_estimate(design, y, Spec(proportion(d), d, (0.0, 1.0)))
            est["stratum_population"] = int(design.population[design.keys.index(stratum)])
            block[f"other_subject_flags_real|{stratum}"] = est
    return block


# ---------------------------------------------------------------- calculus


CLASH_LABELS = ("elaborate", "supersede", "revise")


def calculus_splits(rows: list[dict]) -> dict[str, str]:
    return grouped_split({r["item_id"]: r["book"] for r in rows}, DEV_FRACTION, SEED)


def calculus_estimates(sheet_rows: list[dict], final: dict[str, dict],
                       split: dict[str, str]) -> dict[str, dict]:
    # Variance strata: the rule that decided the clash.
    design = Design([r["stratum"] for r in sheet_rows],
                    [float(r["stratum_population"]) for r in sheet_rows],
                    [r["rule"] for r in sheet_rows])
    labels = [final[r["item_id"]]["label"] for r in sheet_rows]
    values = [final[r["item_id"]]["correct_value"] for r in sheet_rows]
    applied = [_norm(r["applied_op"]) for r in sheet_rows]
    op_right = np.array([np.nan if lab == UNSURE else float(lab == op)
                         for lab, op in zip(labels, applied, strict=True)])
    error = _outcome(labels, lambda v: v == "extraction_error")
    live_right = _outcome(values, lambda v: v in ("new", "both"))
    lost_old = _outcome(values, lambda v: v == "old")
    neither = _outcome(values, lambda v: v == "neither")
    both = _outcome(values, lambda v: v == "both")
    not_error = np.array([lab != "extraction_error" for lab in labels])

    out: dict[str, dict] = {}
    for part in ("all", "dev", "test"):
        here = np.array([part == "all" or split[r["item_id"]] == part for r in sheet_rows])
        block: dict[str, dict] = {}

        def prop(name: str, y: np.ndarray, domain: np.ndarray, block: dict = block) -> None:
            if domain.any():
                block[name] = run_estimate(design, y, Spec(proportion(domain), domain,
                                                           (0.0, 1.0)))

        groups = {"all": here}
        for col in ("applied_op", "rule", "corpus"):
            for v in sorted({r[col] for r in sheet_rows}):
                groups[f"{col}={v}"] = here & _eq(sheet_rows, col, v)
        for g, d in groups.items():
            # 4c: does the op the calculus applied match the clash the text shows?
            prop(f"op_correct|{g}", op_right, d)
            prop(f"op_correct_given_real_clash|{g}", op_right, d & not_error)
            prop(f"extraction_error_rate|{g}", error, d)
            # 4d: every op leaves the new value live, so the calculus and an
            # overwrite-only store hold the same present value; append-only keeps
            # both live, which is right only when both hold.
            prop(f"present_value_correct|{g}", live_right, d)
            prop(f"present_value_correct_given_real_clash|{g}", live_right, d & not_error)
            prop(f"old_value_was_correct|{g}", lost_old, d)
            prop(f"neither_value_correct|{g}", neither, d)
            prop(f"both_values_hold|{g}", both, d)
        for op in CLASH_LABELS:
            y = _outcome(labels, lambda v, op=op: v == op)
            for g in ("all", *(f"applied_op={a}" for a in sorted(set(applied)))):
                prop(f"human_label={op}|{g}", y, groups[g])
        out[part] = block
    return out


# ---------------------------------------------------------------- driver


def estimates(sheet_dir: Path, generation_dir: Path | None,
              argv: list[str] | None = None) -> dict:
    merged = _merged(sheet_dir)
    kind = schema_of(list(merged[0]))
    decisions = decision_columns(SCHEMAS[kind])
    final, pending = final_labels(merged, decisions)
    rows = _read(sheet_dir / "sheet.csv")
    inputs = [sheet_dir / "sheet.csv", sheet_dir / "labels_merged.csv"]
    if kind == "detector":
        gen = generation_dir or Path("artifacts/hub/generation")
        split = detector_splits(rows, gen)
        body = detector_estimates(rows, final, split)
        group = "premise content (premise_fingerprint)"
        inputs += [gen / f"{r}.json" for r in sorted({r["run"] for r in rows})]
    else:
        split = calculus_splits(rows)
        body = calculus_estimates(rows, final, split)
        group = "novel (book)"
    provisional = bool(sum(pending.values()))
    groups_of = Counter(split.values())
    out = {
        "sheet": kind,
        "status": "PROVISIONAL" if provisional else "final",
        "pending_adjudication": pending,
        "note": (
            "Stratum-weighted (stratum_population / definite rows in the stratum), "
            f"{N_BOOT} stratified bootstrap replicates (seed {BOOT_SEED}) for ci95. "
            "unsure_both_ways is the plan's sensitivity bound. "
            + ("Unadjudicated disagreements count as unsure; these numbers move when "
               "adjudication is done. " if provisional else "")
            + ("7B runs only (pdnc-qwen7b-w3200, litbank-qwen7b-w1200)."
               if kind == "calculus" else
               "Recall counts misses per unflagged subject mention and hits per flagged "
               "chapter-fact, so it is a lower bound on chapter-level recall.")
        ),
        "split": {"group": group, "dev_fraction": DEV_FRACTION, "seed": SEED,
                  "items": dict(sorted(groups_of.items()))},
        "estimates": body,
        "provenance": provenance("dsg.eval.audit_analysis", argv,
                                 {"split": SEED, "bootstrap": BOOT_SEED}, inputs),
    }
    (sheet_dir / "estimates.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (sheet_dir / "estimates.md").write_text(summary_markdown(out), encoding="utf-8")
    return out


def summary_markdown(out: dict) -> str:
    """The headline estimates as a table: every estimate without a breakdown,
    plus every breakdown with at least ten rows, on all rows and on test."""
    def f(x: float | None) -> str:
        return "–" if x is None else f"{x:.3f}"

    lines = [f"# {out['sheet'].capitalize()} audit estimates ({out['status']})", "",
             "Generated by `python -m dsg.eval.audit_analysis estimates`; the numbers "
             "live in `estimates.json`. " + out["note"], ""]
    if out["pending_adjudication"]:
        pend = ", ".join(f"{k} {v}" for k, v in out["pending_adjudication"].items())
        lines += [f"**Pending adjudication:** {pend}. These rows count as `unsure`.", ""]
    for part in ("all", "test"):
        lines += [f"## {part} rows", "",
                  "| estimate | value | 95% CI | unsure both ways | n | unsure |",
                  "|---|---|---|---|---|---|"]
        for name, e in out["estimates"][part].items():
            if "|" in name and not name.endswith("|all") and e["n_rows"] < 10:
                continue
            lo, hi = e["unsure_both_ways"]
            cell = name.replace("|", "\\|")
            lines.append(f"| `{cell}` | {f(e['estimate'])} | {f(e['ci95'][0])}–"
                         f"{f(e['ci95'][1])} | {f(lo)}–{f(hi)} | {e['n_rows']} | "
                         f"{e['n_unsure']} |")
        lines.append("")
    return "\n".join(lines)


def _fmt(e: dict) -> str:
    def f(x: float | None) -> str:
        return "  -  " if x is None else f"{x:.3f}"
    lo, hi = e["unsure_both_ways"]
    return (f"{f(e['estimate'])} [{f(e['ci95'][0])}, {f(e['ci95'][1])}]"
            f"  unsure {e['n_unsure']:>2} -> [{f(lo)}, {f(hi)}]  n={e['n_rows']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dsg.eval.audit_analysis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agreement", help="agreement on the overlap rows, written once")
    a.add_argument("--sheet", required=True)
    e = sub.add_parser("estimates", help="stratum-weighted estimates from the final labels")
    e.add_argument("--sheet", required=True)
    e.add_argument("--generation", default=None)
    e.add_argument("--show", default="test", choices=("all", "dev", "test"))
    args = p.parse_args(argv)
    sheet = Path(args.sheet)
    if args.cmd == "agreement":
        report, written = freeze_agreement(sheet, argv)
        status = "wrote" if written else "unchanged (frozen):"
        print(f"{status} {sheet.as_posix()}/agreement.json")
        for c, block in report["labels"].items():
            g = block["inter_annotator"]["all"]
            print(f"  {c:16} n={g['n']:>3} observed={g['observed']:.3f} "
                  f"kappa={g['cohen_kappa']:.3f} AC1={g['gwet_ac1']:.3f}")
        if report["same_person_pairs"]:
            print(f"  same-person pairs reported apart: {', '.join(report['same_person_pairs'])}")
        return 0
    out = estimates(sheet, Path(args.generation) if args.generation else None, argv)
    print(f"{out['status']} {sheet.as_posix()}/estimates.json  "
          f"pending={out['pending_adjudication']}")
    for name, est in out["estimates"][args.show].items():
        if "|" not in name or name.endswith("|all"):
            print(f"  {name:48} {_fmt(est)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
