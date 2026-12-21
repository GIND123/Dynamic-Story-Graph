"""The pilot analysis: its test, its family, and its refusal of a partial run."""

from __future__ import annotations

import json

import pytest

from dsg.eval.pilot import COMPARISONS, PRIMARY, compare, sign_flip_p


def test_sign_flip_is_exact_for_small_samples():
    # Eight stories all favouring one arm: only the all-same and all-flipped
    # sign patterns are as extreme, so p = 2 / 256.
    assert sign_flip_p([0.1] * 8) == pytest.approx(2 / 256)
    assert sign_flip_p([0.0] * 8) == 1.0
    assert sign_flip_p([0.1, -0.1]) == 1.0


def test_sign_flip_monte_carlo_never_returns_zero():
    p = sign_flip_p([0.2] * 30, n_draws=2_000)
    assert 0 < p < 0.01


def _scores(rates: dict[str, list[float]]) -> dict[str, dict[str, dict]]:
    return {c: {f"s{i}": {"violation_rate": v} for i, v in enumerate(vs)}
            for c, vs in rates.items()}


def test_family_is_the_fixed_six_and_primary_is_marked():
    arms = {c for pair in COMPARISONS for c in pair}
    rows = compare(_scores({c: [0.1] * 8 for c in arms}), n_boot=200)
    assert len(rows) == 6 == len(COMPARISONS)
    assert [r["primary"] for r in rows] == [True, False, False, False, False, False]
    assert rows[0]["comparison"] == f"{PRIMARY[0]}_vs_{PRIMARY[1]}"
    assert all(r["p_holm"] == 1.0 for r in rows)


def test_holm_adjusts_within_the_family():
    arms = {c for pair in COMPARISONS for c in pair}
    rates = {c: [0.2] * 8 for c in arms}
    rates["base:canon-state"] = [0.0] * 8
    rows = {r["comparison"]: r for r in compare(_scores(rates), n_boot=200)}
    primary = rows[f"{PRIMARY[0]}_vs_{PRIMARY[1]}"]
    assert primary["mean_delta"] == pytest.approx(-0.2)
    assert primary["stories_a_better"] == 8
    assert primary["p_raw"] == pytest.approx(2 / 256)
    assert primary["p_holm"] == pytest.approx(min(1.0, 6 * 2 / 256))


def test_refuses_an_unfinished_run(tmp_path):
    from dsg.eval.pilot import analyse

    path = tmp_path / "pilot.json"
    path.write_text(json.dumps({"meta": {"chapters": 8, "chapters_done": 3},
                                "premises": [], "records": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="incomplete"):
        analyse(path, n_boot=10)


def test_e2_plan_is_a_family_of_three_with_the_summary_comparison_first():
    from dsg.eval.pilot import PLANS

    plan = PLANS["e2-laptop"]
    arms = {c for pair in plan.comparisons for c in pair}
    assert arms == {"base:last-chapter", "base:full-context", "base:rolling-summary",
                    "base:canon-state", "base:canon-hybrid"}
    rates = {c: [0.2] * 16 for c in arms}
    rates["base:canon-state"] = [0.0] * 16
    rows = compare(_scores(rates), n_boot=200, plan=plan)
    assert [r["primary"] for r in rows] == [True, False, False]
    assert rows[0]["comparison"] == "base:canon-state_vs_base:rolling-summary"
    # 16 stories all one way: exact p = 2 / 2^16, Holm over three.
    assert rows[0]["p_holm"] == pytest.approx(3 * 2 / 2**16)


def test_curve_reads_the_cumulative_share_at_each_chapter(monkeypatch):
    from types import SimpleNamespace

    from dsg.eval import pilot

    runs = [SimpleNamespace(condition="a", cumulative=[0.0, 0.125, 0.25]),
            SimpleNamespace(condition="a", cumulative=[0.0, 0.0, 0.125])]
    monkeypatch.setattr(pilot, "score_runs", lambda payload, detector: runs)
    assert pilot.curve({}, (1, 3)) == {"a": {"1": 0.0, "3": 0.1875}}
