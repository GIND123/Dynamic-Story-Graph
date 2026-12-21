"""Stratum-weighted audit estimates and the agreement freeze."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from dsg.eval import audit_analysis as aa

NAN = float("nan")


def _estimate(strata, pops, y, estimator, fills=(0.0, 1.0), var=None):
    design = aa.Design(strata, pops, var, n_boot=200, seed=0)
    y = np.array(y, dtype=float)
    domain = estimator[1]
    return aa.run_estimate(design, y, aa.Spec(estimator[0], domain, fills))


def test_precision_is_weighted_by_stratum_population():
    # Stratum A stands for 10 rows, B for 90; two sampled from each.
    strata, pops = ["A", "A", "B", "B"], [10, 10, 90, 90]
    domain = np.ones(4, dtype=bool)
    est = _estimate(strata, pops, [1, 1, 1, 0], (aa.proportion(domain), domain))
    assert est["estimate"] == pytest.approx((10 * 1 + 90 * 0.5) / 100)


def test_unsure_rows_are_spread_over_their_stratum_and_bounded_both_ways():
    strata, pops = ["A", "A", "B", "B"], [10, 10, 90, 90]
    domain = np.ones(4, dtype=bool)
    est = _estimate(strata, pops, [1, 1, 1, NAN], (aa.proportion(domain), domain))
    # B's one definite row stands for all 90.
    assert est["estimate"] == pytest.approx(1.0)
    assert est["unsure_both_ways"] == [pytest.approx(0.55), pytest.approx(1.0)]
    assert est["n_unsure"] == 1 and est["unsure_by_stratum"] == {"B": 1}


def test_recall_combines_flagged_hits_with_weighted_misses():
    # 10 flagged, all real; 1000 unflagged, 10 sampled, one real -> 100 missed.
    strata = ["flag"] * 2 + ["miss"] * 10
    pops = [10] * 2 + [1000] * 10
    y = [1, 1] + [1] + [0] * 9
    hits = np.array([True] * 2 + [False] * 10)
    est = _estimate(strata, pops, y, (aa.recall(hits, ~hits), np.ones(12, dtype=bool)),
                    fills=(np.where(hits, 0.0, 1.0), np.where(hits, 1.0, 0.0)))
    assert est["estimate"] == pytest.approx(10 / 110)


def test_domain_estimate_keeps_full_sample_weights():
    strata, pops = ["A", "A", "B", "B"], [10, 10, 90, 90]
    domain = np.array([True, False, True, False])
    est = _estimate(strata, pops, [1, 0, 0, 1], (aa.proportion(domain), domain))
    # Each A row stands for 5, each B row for 45, whichever rows the domain keeps.
    assert est["estimate"] == pytest.approx(5 / (5 + 45))
    assert est["n_rows"] == 2


def test_bootstrap_interval_is_deterministic_and_covers_the_estimate():
    rng = np.random.default_rng(1)
    strata = [f"s{i % 7}" for i in range(70)]
    pops = [50] * 70
    y = rng.integers(0, 2, 70).astype(float)
    domain = np.ones(70, dtype=bool)
    var = ["all"] * 70
    a = _estimate(strata, pops, y, (aa.proportion(domain), domain), var=var)
    b = _estimate(strata, pops, y, (aa.proportion(domain), domain), var=var)
    assert a == b
    assert a["ci95"][0] <= a["estimate"] <= a["ci95"][1]
    assert a["ci95"][1] - a["ci95"][0] > 0


def test_singleton_strata_get_variance_from_their_variance_stratum():
    strata = [f"s{i}" for i in range(20)]       # one row per sampling stratum
    pops = [5] * 20
    y = [1.0, 0.0] * 10
    domain = np.ones(20, dtype=bool)
    narrow = _estimate(strata, pops, y, (aa.proportion(domain), domain))
    wide = _estimate(strata, pops, y, (aa.proportion(domain), domain), var=["v"] * 20)
    assert narrow["ci95"][0] == narrow["ci95"][1]
    assert wide["ci95"][1] - wide["ci95"][0] > 0.1


MERGED_COLS = ["item_id", "annotator_a", "real_violation", "real_restatement", "labeller",
               "notes", "annotator_b", "real_violation_b", "real_restatement_b",
               "labeller_b", "notes_b", "real_violation_adjudicated",
               "real_restatement_adjudicated", "adjudication_notes"]


def _row(item, a, b=None, adj="n/a", who=("CB", "SK")):
    r = dict.fromkeys(MERGED_COLS, "")
    r.update(item_id=item, annotator_a="annotator_01", real_violation=a,
             real_restatement="n/a", labeller=who[0], real_violation_adjudicated="n/a",
             real_restatement_adjudicated="n/a")
    if b is not None:
        r.update(annotator_b="annotator_02", real_violation_b=b, real_restatement_b="n/a",
                 labeller_b=who[1], real_violation_adjudicated=adj)
    return r


def test_final_labels_follow_the_plan():
    merged = [_row("D1", "yes"), _row("D2", "no", "no"), _row("D3", "yes", "no", adj="no"),
              _row("D4", "yes", "no", adj="")]
    final, pending = aa.final_labels(merged, ["real_violation", "real_restatement"])
    assert [final[i]["real_violation"] for i in ("D1", "D2", "D3", "D4")] == \
        ["yes", "no", "no", "unsure"]
    assert pending == {"real_violation": 1}


def _write(path, cols, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _sheet_dir(tmp_path, merged):
    _write(tmp_path / "labels_merged.csv", MERGED_COLS, merged)
    sheet = [{"item_id": r["item_id"], "item_type": "flagged_violation", "stratum": "s",
              "real_violation": "", "real_restatement": "n/a"} for r in merged]
    _write(tmp_path / "sheet.csv", list(sheet[0]), sheet)
    (tmp_path / "annotators").mkdir()
    return tmp_path


def test_same_person_pairs_are_reported_apart(tmp_path):
    merged = [_row("D1", "yes", "yes"), _row("D2", "no", "yes"),
              _row("D3", "yes", "no", who=("SK", "SK"))]
    report = aa.agreement_report(_sheet_dir(tmp_path, merged))
    assert report["same_person_pairs"] == ["D3"]
    assert report["inter_annotator_pairs"] == 2
    inter = report["labels"]["real_violation"]["inter_annotator"]["all"]
    assert inter["n"] == 2 and inter["observed"] == 0.5


def test_agreement_is_frozen_once_written(tmp_path):
    merged = [_row("D1", "yes", "yes"), _row("D2", "no", "yes", adj="")]
    sheet = _sheet_dir(tmp_path, merged)
    first, written = aa.freeze_agreement(sheet, [])
    assert written
    # Adjudication does not touch the frozen numbers.
    merged[1]["real_violation_adjudicated"] = "yes"
    _write(sheet / "labels_merged.csv", MERGED_COLS, merged)
    again, written = aa.freeze_agreement(sheet, [])
    assert not written and again == json.loads((sheet / "agreement.json").read_text("utf-8"))
    # Changing an original label is refused.
    merged[1]["real_violation"] = "yes"
    _write(sheet / "labels_merged.csv", MERGED_COLS, merged)
    with pytest.raises(SystemExit, match="frozen"):
        aa.freeze_agreement(sheet, [])
