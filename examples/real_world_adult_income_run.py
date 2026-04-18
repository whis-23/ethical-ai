#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run Ethical AI Validator on real-world models using the Adult Income dataset.

This script trains Logistic Regression, RandomForest, and a third model
(XGBoost when installed, otherwise Gradient Boosting), runs bias/fairness
audits, and generates compliance PDF reports for each model.

One-command run with report + pytest validation:
    python examples/real_world_adult_income_run.py --run-pytest
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ethical_ai_validator import EthicalAIValidator  # noqa: E402


class DataUnavailableError(RuntimeError):
    """Raised when a required real-world dataset cannot be loaded."""


def _find_column(columns: pd.Index, expected_name: str) -> str:
    """Find a column name case-insensitively."""
    lower_map = {str(col).lower(): str(col) for col in columns}
    match = lower_map.get(expected_name.lower())
    if match is None:
        raise ValueError("Missing required column: {}".format(expected_name))
    return match


def _load_adult_income_dataset(sample_size: int, random_state: int) -> Tuple[pd.DataFrame, pd.Series]:
    """Load and preprocess the Adult Income dataset from OpenML."""
    try:
        try:
            dataset = fetch_openml(
                name="adult", version=2, as_frame=True, parser="auto")
        except TypeError:
            dataset = fetch_openml(name="adult", version=2, as_frame=True)
    except Exception as exc:
        raise DataUnavailableError(
            "Could not download Adult Income dataset from OpenML. "
            "Check internet access and try again."
        ) from exc

    if getattr(dataset, "frame", None) is not None:
        frame = dataset.frame.copy()
    else:
        data_frame = pd.DataFrame(dataset.data)
        target_series = pd.Series(dataset.target, name="class")
        frame = pd.concat([data_frame, target_series], axis=1)

    target_column = None
    if isinstance(getattr(dataset, "target", None), pd.Series):
        candidate = str(dataset.target.name)
        if candidate in frame.columns:
            target_column = candidate

    if target_column is None:
        for candidate in ("class", "income", "target"):
            if candidate in frame.columns:
                target_column = candidate
                break

    if target_column is None:
        raise DataUnavailableError(
            "Could not determine target column in Adult dataset")

    frame = frame.dropna(subset=[target_column]).reset_index(drop=True)

    if sample_size > 0 and sample_size < len(frame):
        frame = frame.sample(
            n=sample_size, random_state=random_state).reset_index(drop=True)

    y_raw = frame[target_column].astype(str).str.replace(
        ".", "", regex=False).str.strip()
    y = (y_raw == ">50K").astype(int)

    if y.nunique() < 2:
        raise DataUnavailableError(
            "Adult dataset did not produce a binary target")

    X = frame.drop(columns=[target_column]).copy()
    return X, y


def _build_age_groups(age_series: pd.Series) -> pd.Series:
    """Bucket ages into coarse age groups for fairness analysis."""
    age_numeric = pd.to_numeric(age_series, errors="coerce")

    if age_numeric.notna().any():
        fallback_age = float(age_numeric.median())
    else:
        fallback_age = 35.0

    age_numeric = age_numeric.fillna(fallback_age)

    groups = pd.cut(
        age_numeric,
        bins=[0, 25, 35, 50, 120],
        labels=["18-25", "26-35", "36-50", "50+"],
        include_lowest=True,
    )

    return groups.astype(str).replace("nan", "unknown")


def _create_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Create a fresh preprocessor instance for each model."""
    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric_columns = [
        col for col in X_train.columns if col not in categorical_columns]

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))])

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_columns),
            ("numeric", numeric_pipeline, numeric_columns),
        ]
    )


def _run_single_model_audit(
    model_key: str,
    model_display_name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    protected_attributes: Dict[str, list],
    output_dir_path: Path,
    report_name: str,
    sample_size: int,
    test_size: float,
    bias_threshold: float,
    fairness_threshold: float,
) -> Dict[str, Any]:
    """Fit one model, run audits, and generate one compliance report."""
    preprocessor = _create_preprocessor(X_train)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    validator = EthicalAIValidator(
        config={
            "bias_threshold": bias_threshold,
            "fairness_threshold": fairness_threshold,
        }
    )

    bias_report = validator.audit_bias(
        predictions=predictions,
        true_labels=y_test.to_numpy(),
        protected_attributes=protected_attributes,
    )

    fairness_metrics = validator.calculate_fairness_metrics(
        predictions=predictions,
        protected_attributes=protected_attributes,
    )

    mitigations = validator.suggest_mitigations(bias_report)

    report_output_path = output_dir_path / report_name
    metadata = {
        "model_name": model_display_name,
        "model_version": "1.0",
        "scenario": "Real-world Adult Income fairness audit ({})".format(model_key),
        "sample_size": int(sample_size),
        "test_size": float(test_size),
        "hyperparameters": model.named_steps["classifier"].get_params(),
        "bias_report": bias_report,
        "fairness_metrics": fairness_metrics,
    }

    audit_criteria = {
        "bias_threshold": bias_threshold,
        "fairness_threshold": fairness_threshold,
    }

    report_path = validator.generate_compliance_report(
        metadata,
        audit_criteria,
        output_path=str(report_output_path),
    )

    fairness_scores = fairness_metrics.get("fairness_scores", {})
    min_fairness_score = (
        min(metric.get("fairness_score", 0.0)
            for metric in fairness_scores.values())
        if fairness_scores
        else 0.0
    )
    max_bias_score = float(
        bias_report["bias_score"].max()) if not bias_report.empty else 0.0
    passes_thresholds = bool(fairness_scores) and (
        max_bias_score <= bias_threshold and min_fairness_score >= fairness_threshold
    )

    return {
        "model_key": model_key,
        "model_name": model_display_name,
        "report_path": str(report_path),
        "bias_report": bias_report,
        "fairness_metrics": fairness_metrics,
        "mitigations": mitigations,
        "max_bias_score": max_bias_score,
        "min_fairness_score": float(min_fairness_score),
        "passes_thresholds": bool(passes_thresholds),
    }


def _build_model_specs(
    random_state: int,
    report_name: str,
    random_forest_report_name: str,
    third_report_name: Optional[str],
    prefer_xgboost: bool,
) -> List[Dict[str, Any]]:
    """Build model specifications used by the shared audit pipeline."""
    specs: List[Dict[str, Any]] = [
        {
            "key": "logistic_regression",
            "display_name": "LogisticRegression",
            "estimator": LogisticRegression(
                max_iter=1000,
                solver="liblinear",
                class_weight="balanced",
                random_state=random_state,
            ),
            "report_name": report_name,
            "origin": "baseline",
        },
        {
            "key": "random_forest",
            "display_name": "RandomForestClassifier",
            "estimator": RandomForestClassifier(
                n_estimators=250,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
            "report_name": random_forest_report_name,
            "origin": "baseline",
        },
    ]

    third_spec: Dict[str, Any]
    if prefer_xgboost:
        try:
            import xgboost as xgb  # type: ignore

            third_spec = {
                "key": "xgboost",
                "display_name": "XGBoostClassifier",
                "estimator": xgb.XGBClassifier(
                    n_estimators=250,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=1.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
                "report_name": third_report_name or "adult_income_xgboost_compliance_report.pdf",
                "origin": "xgboost",
            }
        except Exception:
            third_spec = {
                "key": "gradient_boosting",
                "display_name": "GradientBoostingClassifier",
                "estimator": GradientBoostingClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=3,
                    random_state=random_state,
                ),
                "report_name": third_report_name or "adult_income_gradient_boosting_compliance_report.pdf",
                "origin": "fallback",
            }
    else:
        third_spec = {
            "key": "gradient_boosting",
            "display_name": "GradientBoostingClassifier",
            "estimator": GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=random_state,
            ),
            "report_name": third_report_name or "adult_income_gradient_boosting_compliance_report.pdf",
            "origin": "forced_fallback",
        }

    specs.append(third_spec)
    return specs


def _build_model_rankings(model_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Build fairness and bias rankings across all audited models."""
    fairness_sorted = sorted(
        model_results.items(),
        key=lambda item: item[1]["min_fairness_score"],
        reverse=True,
    )
    bias_sorted = sorted(
        model_results.items(),
        key=lambda item: item[1]["max_bias_score"],
    )

    fairness_ranking = [
        {
            "rank": index + 1,
            "model_key": model_key,
            "model_name": result["model_name"],
            "min_fairness_score": result["min_fairness_score"],
        }
        for index, (model_key, result) in enumerate(fairness_sorted)
    ]
    bias_ranking = [
        {
            "rank": index + 1,
            "model_key": model_key,
            "model_name": result["model_name"],
            "max_bias_score": result["max_bias_score"],
        }
        for index, (model_key, result) in enumerate(bias_sorted)
    ]

    pairwise_vs_logreg = {}
    baseline_key = "logistic_regression"
    baseline = model_results.get(baseline_key)
    if baseline is not None:
        for model_key, result in model_results.items():
            if model_key == baseline_key:
                continue
            pairwise_vs_logreg[model_key] = {
                "fairness_delta_vs_logreg": float(
                    result["min_fairness_score"] -
                    baseline["min_fairness_score"]
                ),
                "bias_delta_vs_logreg": float(
                    result["max_bias_score"] - baseline["max_bias_score"]
                ),
            }

    return {
        "fairness_ranking": fairness_ranking,
        "bias_ranking": bias_ranking,
        "best_fairness_model": fairness_ranking[0]["model_key"] if fairness_ranking else None,
        "lowest_bias_model": bias_ranking[0]["model_key"] if bias_ranking else None,
        "pairwise_vs_logistic_regression": pairwise_vs_logreg,
    }


def run_adult_income_audit(
    sample_size: int = 12000,
    test_size: float = 0.25,
    random_state: int = 42,
    output_dir: Any = None,
    report_name: str = "adult_income_logreg_compliance_report.pdf",
    random_forest_report_name: str = "adult_income_random_forest_compliance_report.pdf",
    third_report_name: Optional[str] = None,
    bias_threshold: float = 0.30,
    fairness_threshold: float = 0.55,
    prefer_xgboost: bool = True,
) -> Dict[str, Any]:
    """
    Train three real models, run ethics audits, and generate compliance reports.

    Returns a dictionary containing per-model artifacts and ranking comparison.
    """
    X, y = _load_adult_income_dataset(
        sample_size=sample_size, random_state=random_state)

    sex_col = _find_column(X.columns, "sex")
    race_col = _find_column(X.columns, "race")
    age_col = _find_column(X.columns, "age")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    protected_attributes = {
        "sex": X_test[sex_col].astype(str).fillna("unknown").tolist(),
        "race": X_test[race_col].astype(str).fillna("unknown").tolist(),
        "age_group": _build_age_groups(X_test[age_col]).tolist(),
    }

    output_dir_path = (
        Path(output_dir) if output_dir else PROJECT_ROOT /
        "example_reports" / "real_world"
    )
    output_dir_path.mkdir(parents=True, exist_ok=True)

    model_specs = _build_model_specs(
        random_state=random_state,
        report_name=report_name,
        random_forest_report_name=random_forest_report_name,
        third_report_name=third_report_name,
        prefer_xgboost=prefer_xgboost,
    )

    model_results: Dict[str, Dict[str, Any]] = {}
    for spec in model_specs:
        model_results[spec["key"]] = _run_single_model_audit(
            model_key=spec["key"],
            model_display_name=spec["display_name"],
            estimator=spec["estimator"],
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            protected_attributes=protected_attributes,
            output_dir_path=output_dir_path,
            report_name=spec["report_name"],
            sample_size=int(len(X)),
            test_size=test_size,
            bias_threshold=bias_threshold,
            fairness_threshold=fairness_threshold,
        )

    comparison = _build_model_rankings(model_results)
    third_model_key = model_specs[2]["key"] if len(model_specs) >= 3 else None
    third_model_origin = model_specs[2].get(
        "origin") if len(model_specs) >= 3 else None

    # Backward-compatible top-level keys map to logistic regression result.
    logistic_result = model_results["logistic_regression"]
    return {
        "models": model_results,
        "comparison": comparison,
        "third_model_key": third_model_key,
        "third_model_origin": third_model_origin,
        "model_order": [spec["key"] for spec in model_specs],
        "report_path": logistic_result["report_path"],
        "bias_report": logistic_result["bias_report"],
        "fairness_metrics": logistic_result["fairness_metrics"],
        "mitigations": logistic_result["mitigations"],
        "max_bias_score": logistic_result["max_bias_score"],
        "min_fairness_score": logistic_result["min_fairness_score"],
        "passes_thresholds": logistic_result["passes_thresholds"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "protected_attributes": list(protected_attributes.keys()),
    }


def _print_summary(results: Dict[str, Any]) -> None:
    """Print concise run summary."""
    print("Real-world Adult Income run completed")
    print(
        "Train/Test rows: {}/{}".format(results["n_train"], results["n_test"]))

    model_results = results.get("models", {})
    for model_key in results.get("model_order", list(model_results.keys())):
        model_result = model_results.get(model_key)
        if not model_result:
            continue
        print("Model [{}] report: {}".format(
            model_key, model_result["report_path"]))
        print("Model [{}] max bias score: {:.4f}".format(
            model_key, model_result["max_bias_score"]))
        print("Model [{}] min fairness score: {:.4f}".format(
            model_key, model_result["min_fairness_score"]))
        print("Model [{}] passes thresholds: {}".format(
            model_key, model_result["passes_thresholds"]))

    comparison = results.get("comparison", {})
    if comparison:
        fairness_ranking = comparison.get("fairness_ranking", [])
        bias_ranking = comparison.get("bias_ranking", [])
        if fairness_ranking:
            fairness_line = ", ".join(
                "{}:{:.4f}".format(item["model_key"],
                                   item["min_fairness_score"])
                for item in fairness_ranking
            )
            print("Fairness ranking (high to low): {}".format(fairness_line))
        if bias_ranking:
            bias_line = ", ".join(
                "{}:{:.4f}".format(item["model_key"], item["max_bias_score"])
                for item in bias_ranking
            )
            print("Bias ranking (low to high): {}".format(bias_line))
        print(
            "Best fairness model: {}".format(
                comparison.get("best_fairness_model", "unknown")
            )
        )
        print(
            "Lowest bias model: {}".format(
                comparison.get("lowest_bias_model", "unknown")
            )
        )
    if results.get("third_model_key"):
        print(
            "Third model selected: {} ({})".format(
                results.get("third_model_key"),
                results.get("third_model_origin", "unknown"),
            )
        )


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run real-world Adult Income ethical AI audit")
    parser.add_argument("--sample-size", type=int, default=12000,
                        help="Number of rows to sample from Adult dataset")
    parser.add_argument("--test-size", type=float,
                        default=0.25, help="Test split ratio")
    parser.add_argument("--random-state", type=int,
                        default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str,
                        default="example_reports/real_world", help="Directory for output report")
    parser.add_argument(
        "--report-name",
        type=str,
        default="adult_income_logreg_compliance_report.pdf",
        help="Logistic regression compliance report filename",
    )
    parser.add_argument(
        "--random-forest-report-name",
        type=str,
        default="adult_income_random_forest_compliance_report.pdf",
        help="Random forest compliance report filename",
    )
    parser.add_argument(
        "--third-report-name",
        type=str,
        default=None,
        help="Third model compliance report filename (XGBoost/fallback)",
    )
    parser.add_argument("--bias-threshold", type=float,
                        default=0.30, help="Bias threshold for summary pass/fail")
    parser.add_argument("--fairness-threshold", type=float,
                        default=0.55, help="Fairness threshold for summary pass/fail")
    parser.add_argument(
        "--disable-xgboost",
        action="store_true",
        help="Force fallback third model (GradientBoosting) even if xgboost is installed",
    )
    parser.add_argument(
        "--run-pytest",
        action="store_true",
        help="After generating report, run pytest validation (tests/test_real_world_models.py)",
    )

    args = parser.parse_args()

    try:
        results = run_adult_income_audit(
            sample_size=args.sample_size,
            test_size=args.test_size,
            random_state=args.random_state,
            output_dir=args.output_dir,
            report_name=args.report_name,
            random_forest_report_name=args.random_forest_report_name,
            third_report_name=args.third_report_name,
            bias_threshold=args.bias_threshold,
            fairness_threshold=args.fairness_threshold,
            prefer_xgboost=not args.disable_xgboost,
        )
    except DataUnavailableError as exc:
        print("Dataset unavailable: {}".format(exc))
        return 2
    except Exception as exc:
        print("Run failed: {}".format(exc))
        return 1

    _print_summary(results)

    if args.run_pytest:
        pytest_command = [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_real_world_models.py",
            "-q",
            "-s",
        ]
        print("Running pytest validation: {}".format(" ".join(pytest_command)))
        completed = subprocess.run(pytest_command, cwd=str(PROJECT_ROOT))
        return int(completed.returncode)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
