"""
Phase 9E — Stage 3 Tests: Real-World Empirical Validation Suite.

Covers:
1. Offline genuine public dataset loading (UCI Breast Cancer & LARS Diabetes) without network calls.
2. User-supplied CSV runner & pending state when no datasets are provided.
3. Strict prohibition on relabeling synthetic data as real-world and zero demo CSV mutation.
4. Zero MongoDB history/benchmark side effects from offline validation runs.
5. Reproducibility, leakage-free per-fold preprocessing, Stage 1 provenance & Stage 2 calibration/conformal reports.
6. CLI report generation (JSON, CSV, Markdown) & responsible limitation disclosures.
"""

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app.errors.exceptions import ValidationAPIError
from app.ml.library import DATASET_CATALOG_DEFINITIONS
from app.ml.preprocessing import TabularPreprocessor
from app.ml.real_world_validation import (
    evaluate_real_world_dataset,
    list_offline_real_world_datasets,
    load_user_csv_dataset_spec,
    run_real_world_validation_suite,
    write_validation_reports,
)
from run_real_world_validation import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILTIN_DATASETS_DIR = REPO_ROOT / "storage" / "datasets"
REPORT_DIR = REPO_ROOT / "documentation" / "ml"


def test_offline_real_world_datasets_documented_and_builtin_demos_untouched():
    specs = list_offline_real_world_datasets()
    assert len(specs) == 2
    by_id = {s["dataset_id"]: s for s in specs}

    bc = by_id["uci_breast_cancer_diagnostic"]
    assert bc["is_synthetic"] is False
    assert bc["task_type"] == "classification"
    assert "UCI" in bc["source"] and bc["license"]

    diab = by_id["lars_diabetes_progression"]
    assert diab["is_synthetic"] is False
    assert diab["task_type"] == "regression"
    assert "LARS" in diab["source"] and diab["license"]

    # Built-in 12 synthetic demo CSVs remain strictly synthetic & small (20..30 rows)
    for item in DATASET_CATALOG_DEFINITIONS:
        assert item["is_synthetic"] is True
        csv_path = BUILTIN_DATASETS_DIR / item["filename"]
        assert csv_path.is_file()
        row_count = sum(1 for _ in csv.reader(csv_path.open(encoding="utf-8"))) - 1
        assert 20 <= row_count <= 30


def test_pending_state_and_synthetic_rejection_guard():
    pending = run_real_world_validation_suite(include_bundled_offline=False, user_datasets=[])
    assert pending["validation_status"] == "pending_user_datasets"
    assert pending["genuine_empirical_validation_completed"] is False
    assert pending["network_access_used"] is False

    # Synthetic data cannot be smuggled into real-world empirical validation
    fake_synth = {
        "dataset_id": "fake_demo",
        "name": "Fake Synthetic",
        "target_column": "y",
        "task_type": "classification",
        "is_synthetic": True,
        "csv_text": "x,y\n1,a\n2,b\n3,a\n4,b\n5,a\n6,b\n7,a\n8,b\n9,a\n10,b\n",
    }
    with pytest.raises(ValidationAPIError):
        run_real_world_validation_suite(include_bundled_offline=False, user_datasets=[fake_synth])


def test_user_csv_evaluation_leakage_prevention_reproducibility_and_no_db_side_effects(tmp_path):
    csv_file = tmp_path / "custom_real_cohort.csv"
    lines = ["f1,f2,cat,target"]
    for i in range(60):
        cat = ["North", "South", "West"][i % 3]
        lbl = "high_risk" if (i * 0.1 + (1 if cat == "North" else 0)) > 3.2 else "low_risk"
        lines.append(f"{i * 1.1:.2f},{(i % 9) * 0.5:.2f},{cat},{lbl}")
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    spec = load_user_csv_dataset_spec(
        csv_path=csv_file,
        target_column="target",
        task_type="classification",
        name="Custom Real Cohort",
        source="Local Clinic Audit CSV",
        license_str="Internal Non-Public Test Fixture",
    )
    assert spec["is_synthetic"] is False
    assert spec["dataset_origin"] == "user_supplied_csv"

    fit_counts: list[int] = []
    orig_fit = TabularPreprocessor.fit

    def spy_fit(self, x_tr, cols):
        fit_counts.append(len(x_tr))
        return orig_fit(self, x_tr, cols)

    with (
        patch.object(TabularPreprocessor, "fit", spy_fit),
        patch("app.repositories.prediction_repository.PredictionRepository.save_prediction") as spy_pred_db,
        patch("app.repositories.benchmark_repository.BenchmarkRepository.save_benchmark") as spy_bench_db,
    ):
        r1 = evaluate_real_world_dataset(spec, cv_folds=5, random_seed=42)
        r2 = evaluate_real_world_dataset(spec, cv_folds=5, random_seed=42)

    # Zero MongoDB prediction_history / benchmark_runs side effects
    assert spy_pred_db.call_count == 0
    assert spy_bench_db.call_count == 0

    # Leakage-free fitting: every fit strictly sees < total valid rows (60)
    assert len(fit_counts) == 12  # 2 identical runs * (1 holdout + 5 CV folds)
    assert all(cnt < 60 for cnt in fit_counts)

    # Deterministic reproducibility across metrics, folds, and statuses (excluding wall-clock timings)
    assert r1["provenance"]["dataset_sha256"] == r2["provenance"]["dataset_sha256"]
    assert r1["validation_config"]["split_fingerprint"] == r2["validation_config"]["split_fingerprint"]
    assert [(c["model_type"], c["status"], c["holdout_metrics"], c["cv_metrics"]) for c in r1["candidates"]] == [
        (c["model_type"], c["status"], c["holdout_metrics"], c["cv_metrics"]) for c in r2["candidates"]
    ]
    assert all(c["holdout_train_time_ms"] >= 0.0 for c in r1["candidates"])


def test_cli_runner_and_generated_reports_integrity(tmp_path):
    csv_file = tmp_path / "reg_sample.csv"
    lines = ["x1,x2,y"] + [f"{i},{i % 5},{2.5 * i + (i % 5):.2f}" for i in range(60)]
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    out_dir = tmp_path / "reports"
    exit_code = cli_main(
        [
            "--csv",
            str(csv_file),
            "--target",
            "y",
            "--task",
            "regression",
            "--no-bundled",
            "--cv-folds",
            "3",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    json_report = json.loads((out_dir / "real_world_validation_report.json").read_text(encoding="utf-8"))
    csv_report = (out_dir / "real_world_validation_summary.csv").read_text(encoding="utf-8")
    md_report = (out_dir / "real_world_validation_summary.md").read_text(encoding="utf-8")

    assert json_report["validation_status"] == "completed"
    assert json_report["network_access_used"] is False
    assert "Ridge_Linear_Regression" in csv_report
    assert "no model family is claimed universally best" in md_report
    assert json_report["datasets"][0]["candidates"][0]["conformal_uncertainty"]["status"] == "ok"

    # Verify committed offline reports on bundled real-world datasets exist & match contract
    persisted_json = REPORT_DIR / "real_world_validation_report.json"
    persisted_md = REPORT_DIR / "real_world_validation_summary.md"
    assert persisted_json.is_file() and persisted_md.is_file()
    main_report = json.loads(persisted_json.read_text(encoding="utf-8"))
    assert main_report["genuine_empirical_validation_completed"] is True
    assert {d["dataset_id"] for d in main_report["datasets"]} == {
        "uci_breast_cancer_diagnostic",
        "lars_diabetes_progression",
    }
