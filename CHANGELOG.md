# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased] - 2026-04-18

### Added

- New real-world audit pipeline script: `examples/real_world_adult_income_run.py`.
- New integration test suite for real-world model validation: `tests/test_real_world_models.py`.

### Changed

- Real-world Adult Income workflow now audits 3 models in one run:
  - `logistic_regression`
  - `random_forest`
  - third model as `xgboost` when available, otherwise `gradient_boosting` fallback
- Added model comparison outputs across all audited models:
  - fairness ranking (high to low)
  - bias ranking (low to high)
  - best fairness model and lowest bias model
  - pairwise fairness/bias deltas vs logistic regression
- Added CLI options in the real-world runner for third-model behavior:
  - `--third-report-name`
  - `--disable-xgboost`

### Notes

- One-command workflow remains supported:
  - `python examples/real_world_adult_income_run.py --run-pytest`
- Generated reports are written under `example_reports/real_world/`.

---

## [1.3.0] - 2025-08-11

### Added

- Scenario and hyperparameters sections in the generated PDF report, including an automatic summary of likely contributing factors based on metrics and parameter heuristics.
- CLI flags `--scenario` and `--hyperparameters` (JSON) to display scenario and hyperparameters alongside metrics output, and to include them in a generated report when `--output` is provided.

### Changed

### Notes

- This is a compatibility-preserving enhancement; existing report generation calls continue to work. Provide `metadata['scenario']` and `metadata['hyperparameters']` to populate the new sections.

---

## [1.1.0] - 2025-08-08

### Added

- Support for specifying `output_path` in `generate_compliance_report`, allowing direct saving to a custom location and automatic directory creation.
- Modal popup in `index.html` to display experiment PDF reports from the GitHub repo, with embedded PDF viewer.
- Adaptive, professional PDF report tables and improved visual design.

### Changed

- Compliance report now includes actual bias/fairness results, realistic compliance status, and dynamic recommendations.
- Version updated to 1.1.0 in all relevant files (`LICENSE`, `README.md`, `pyproject.toml`, `setup.py`, etc).

### Fixed

- Reports now save directly to the correct folder without needing to move files after generation.
- Improved error handling for PDF saving (clear error if save fails).

---

## [1.0.0] - Initial release

- Initial implementation of Ethical AI Validator with bias/fairness/compliance audit and reporting.
