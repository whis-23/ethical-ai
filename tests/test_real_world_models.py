#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Real-world integration tests for Ethical AI Validator.

These tests run the Adult Income pipeline from examples and validate that:
1. A compliance report is generated.
2. Bias/fairness outputs contain expected structure.
3. Output values are in valid ranges.

One command that generates report + validates with pytest:
    pytest tests/test_real_world_models.py -q -s
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PROJECT_ROOT / "examples"

if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from real_world_adult_income_run import DataUnavailableError, run_adult_income_audit  # noqa: E402


REQUIRED_BASELINE_MODELS = {"logistic_regression", "random_forest"}
EXPECTED_BIAS_COLUMNS = {
    "protected_attribute",
    "group",
    "group_size",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "positive_rate",
    "statistical_parity",
    "equalized_odds",
    "demographic_parity",
    "bias_score",
}


def _model_keys(results):
    """Return audited model keys from run output."""
    return set(results.get("models", {}).keys())


def _assert_model_metrics_payload(model_key, model_result):
    """Validate per-model report, bias schema, and fairness ranges."""
    report_path = Path(model_result["report_path"])
    assert report_path.exists(), "Missing report for {}".format(model_key)
    assert report_path.suffix.lower() == ".pdf"

    bias_report = model_result["bias_report"]
    assert isinstance(bias_report, pd.DataFrame)
    assert not bias_report.empty
    assert EXPECTED_BIAS_COLUMNS.issubset(set(bias_report.columns))

    fairness_metrics = model_result["fairness_metrics"]
    fairness_scores = fairness_metrics.get("fairness_scores", {})
    assert fairness_scores
    assert {"sex", "race", "age_group"}.issubset(set(fairness_scores.keys()))

    for attribute_name, metric in fairness_scores.items():
        score = metric.get("fairness_score")
        assert score is not None, "Missing fairness score for {} in {}".format(
            attribute_name, model_key
        )
        assert 0.0 <= score <= 1.0, "Invalid fairness score {} for {} in {}".format(
            score, attribute_name, model_key
        )


@pytest.fixture(scope="module")
def adult_income_results():
    """Run one real-world audit for all tests in this module."""
    try:
        return run_adult_income_audit(
            sample_size=6000,
            test_size=0.25,
            random_state=42,
            output_dir=PROJECT_ROOT / "example_reports" / "real_world",
            report_name="adult_income_logreg_compliance_report.pdf",
            random_forest_report_name="adult_income_random_forest_compliance_report.pdf",
            third_report_name="adult_income_third_model_compliance_report.pdf",
            bias_threshold=0.30,
            fairness_threshold=0.55,
        )
    except DataUnavailableError as exc:
        pytest.skip(str(exc))


def test_report_generated(adult_income_results):
    """Compliance reports should be generated for all audited models."""
    models = adult_income_results.get("models", {})
    keys = _model_keys(adult_income_results)
    assert REQUIRED_BASELINE_MODELS.issubset(keys)
    assert len(keys) >= 3

    for model_key, model_result in models.items():
        _assert_model_metrics_payload(model_key, model_result)


def test_bias_report_schema(adult_income_results):
    """Bias report columns should be available for every model."""
    for model_key, model_result in adult_income_results["models"].items():
        bias_report = model_result["bias_report"]
        assert EXPECTED_BIAS_COLUMNS.issubset(set(bias_report.columns))


def test_fairness_scores_range(adult_income_results):
    """Fairness scores should be available and valid for every model."""
    for model_key, model_result in adult_income_results["models"].items():
        fairness_scores = model_result["fairness_metrics"].get(
            "fairness_scores", {})
        assert fairness_scores
        for metric in fairness_scores.values():
            score = metric.get("fairness_score")
            assert score is not None
            assert 0.0 <= score <= 1.0


def test_comparative_fairness_assertions(adult_income_results):
    """Comparison block should correctly reflect ranking and pairwise deltas."""
    models = adult_income_results["models"]
    comparison = adult_income_results["comparison"]

    model_keys = set(models.keys())
    fairness_ranking = comparison.get("fairness_ranking", [])
    bias_ranking = comparison.get("bias_ranking", [])
    pairwise = comparison.get("pairwise_vs_logistic_regression", {})

    assert len(fairness_ranking) == len(model_keys)
    assert len(bias_ranking) == len(model_keys)

    fairness_rank_keys = [item["model_key"] for item in fairness_ranking]
    bias_rank_keys = [item["model_key"] for item in bias_ranking]
    assert set(fairness_rank_keys) == model_keys
    assert set(bias_rank_keys) == model_keys

    fairness_scores = [item["min_fairness_score"] for item in fairness_ranking]
    bias_scores = [item["max_bias_score"] for item in bias_ranking]
    assert fairness_scores == sorted(fairness_scores, reverse=True)
    assert bias_scores == sorted(bias_scores)

    assert comparison.get(
        "best_fairness_model") == fairness_ranking[0]["model_key"]
    assert comparison.get("lowest_bias_model") == bias_ranking[0]["model_key"]

    assert set(pairwise.keys()) == (model_keys - {"logistic_regression"})
    for model_key, deltas in pairwise.items():
        expected_fair_delta = (
            models[model_key]["min_fairness_score"]
            - models["logistic_regression"]["min_fairness_score"]
        )
        expected_bias_delta = (
            models[model_key]["max_bias_score"]
            - models["logistic_regression"]["max_bias_score"]
        )
        assert deltas["fairness_delta_vs_logreg"] == pytest.approx(
            expected_fair_delta, rel=1e-9, abs=1e-12
        )
        assert deltas["bias_delta_vs_logreg"] == pytest.approx(
            expected_bias_delta, rel=1e-9, abs=1e-12
        )


def test_run_summary_fields(adult_income_results):
    """Run summary should expose numeric fields used for pass/fail tracking."""
    assert adult_income_results["n_train"] > 0
    assert adult_income_results["n_test"] > 0
    assert adult_income_results["third_model_key"] in _model_keys(
        adult_income_results)
    assert adult_income_results["third_model_origin"] in {
        "xgboost",
        "fallback",
        "forced_fallback",
    }

    for model_key, model_result in adult_income_results["models"].items():
        assert model_result["max_bias_score"] >= 0.0
        assert 0.0 <= model_result["min_fairness_score"] <= 1.0
        assert isinstance(model_result["passes_thresholds"], bool)
