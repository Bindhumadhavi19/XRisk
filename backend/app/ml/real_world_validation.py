"""
Offline Real-World Empirical Validation Suite for XRisk (Stage 3 / E3).

Strictly separate from the 12 built-in synthetic demo CSVs (`storage/datasets/*.csv`)
and completely isolated from `prediction_history` / `benchmark_runs` persistence.
Never accesses the network or downloads remote datasets; evaluates genuinely available
offline public datasets (via scikit-learn's bundled datasets) and/or explicit
user-supplied CSV files using XRisk's leakage-safe splitting, preprocessing,
Stage 1 provenance, and Stage 2 calibration / conformal uncertainty diagnostics.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any

from app.errors.exceptions import ValidationAPIError
from app.ml.benchmarking import run_model_benchmark
from app.ml.dataset import parse_csv_bytes, parse_csv_text, split_train_test, validate_and_prepare_dataset
from app.ml.evaluation import (
    assess_sample_and_imbalance_warnings,
    compute_split_conformal_regression_uncertainty,
)
from app.ml.models import create_model
from app.ml.preprocessing import TabularPreprocessor

PREFERRED_MIN_ROWS = 500


def _build_breast_cancer_dataset_spec() -> dict[str, Any]:
    """Load the genuine UCI Wisconsin Breast Cancer (Diagnostic) dataset offline."""
    from sklearn.datasets import load_breast_cancer

    bunch = load_breast_cancer()
    headers = [str(name).strip().replace(" ", "_") for name in bunch.feature_names] + ["diagnosis"]
    target_names = [str(lbl) for lbl in bunch.target_names]  # ['malignant', 'benign']

    lines = [",".join(headers)]
    for row_vals, target_idx in zip(bunch.data.tolist(), bunch.target.tolist()):
        formatted_vals = [f"{float(v):.6g}" for v in row_vals]
        formatted_vals.append(target_names[int(target_idx)])
        lines.append(",".join(formatted_vals))

    csv_text = "\n".join(lines)
    return {
        "dataset_id": "uci_breast_cancer_diagnostic",
        "name": "Breast Cancer Wisconsin (Diagnostic)",
        "domain": "Clinical Oncology / Healthcare",
        "task_type": "classification",
        "target_column": "diagnosis",
        "target_definition": (
            "Binary FNA breast mass diagnosis: 'malignant' (positive adverse class) vs 'benign' "
            "computed from digitized fine-needle aspirate nuclear morphology."
        ),
        "source": (
            "UCI Machine Learning Repository — WDBC (Street, Wolberg & Mangasarian, "
            "IS&T/SPIE 1993; Operations Research 1995) bundled offline in scikit-learn"
        ),
        "license": "CC BY 4.0 (UCI ML Repository) / BSD-3-Clause (scikit-learn)",
        "dataset_origin": "sklearn_offline_builtin_real_world",
        "is_synthetic": False,
        "dataset_limitations": [
            "569 clinical instances with continuous numeric morphological features only (no categorical features or natural missingness).",
            "Diagnostic biopsy cohort characteristics differ from general screening populations.",
        ],
        "csv_text": csv_text,
    }


def _build_diabetes_dataset_spec() -> dict[str, Any]:
    """Load the genuine LARS Diabetes Disease Progression dataset offline."""
    from sklearn.datasets import load_diabetes

    bunch = load_diabetes()
    headers = [str(name).strip().replace(" ", "_") for name in bunch.feature_names] + [
        "disease_progression_1yr"
    ]

    lines = [",".join(headers)]
    for row_vals, target_val in zip(bunch.data.tolist(), bunch.target.tolist()):
        formatted_vals = [f"{float(v):.8g}" for v in row_vals]
        formatted_vals.append(f"{float(target_val):.4g}")
        lines.append(",".join(formatted_vals))

    csv_text = "\n".join(lines)
    return {
        "dataset_id": "lars_diabetes_progression",
        "name": "Diabetes Quantitative Disease Progression (LARS)",
        "domain": "Endocrinology / Clinical Risk",
        "task_type": "regression",
        "target_column": "disease_progression_1yr",
        "target_definition": (
            "Quantitative measure of diabetes disease progression one year after baseline "
            "from 10 clinical physiological predictors (age, sex, BMI, BP, 6 blood serum markers)."
        ),
        "source": (
            "LARS Study (Efron, Hastie, Johnstone & Tibshirani, Annals of Statistics 2004; "
            "https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html) bundled offline in scikit-learn"
        ),
        "license": "Public Research Benchmark / BSD-3-Clause (scikit-learn)",
        "dataset_origin": "sklearn_offline_builtin_real_world",
        "is_synthetic": False,
        "dataset_limitations": [
            "442 rows (< 500 preferred threshold), limiting statistical power for small subgroup comparisons.",
            "All 10 features are published pre-centered and L2-normalized by scikit-learn (sex appears as binary normalized values).",
        ],
        "csv_text": csv_text,
    }


def list_offline_real_world_datasets() -> list[dict[str, Any]]:
    """Return genuine offline real-world dataset specifications bundled cleanly in Python env."""
    return [
        _build_breast_cancer_dataset_spec(),
        _build_diabetes_dataset_spec(),
    ]


def load_user_csv_dataset_spec(
    *,
    csv_path: str | Path,
    target_column: str,
    task_type: str = "auto",
    dataset_id: str | None = None,
    name: str | None = None,
    domain: str = "User-Supplied Domain",
    target_definition: str = "User-specified target column",
    source: str | None = None,
    license_str: str = "User-Provided Dataset (Subject to Original License)",
) -> dict[str, Any]:
    """Load and validate an explicit local CSV file supplied by the user/evaluator."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"User CSV dataset not found: {path}")

    raw_bytes = path.read_bytes()
    headers, rows = parse_csv_bytes(raw_bytes, filename=path.name)
    _feat_cols, _valid_rows, _targets, resolved_task = validate_and_prepare_dataset(
        headers=headers,
        rows=rows,
        target_column=target_column,
        requested_task_type=task_type,
    )
    slug = (dataset_id or path.stem).strip().lower().replace(" ", "_")
    return {
        "dataset_id": slug,
        "name": name or path.name,
        "domain": domain,
        "task_type": resolved_task,
        "target_column": target_column.strip(),
        "target_definition": target_definition,
        "source": source or f"Local CSV File ({path.name})",
        "license": license_str,
        "dataset_origin": "user_supplied_csv",
        "is_synthetic": False,
        "dataset_limitations": [],
        "csv_text": raw_bytes.decode("utf-8-sig"),
        "filename": path.name,
    }


def evaluate_real_world_dataset(
    spec: dict[str, Any],
    *,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_seed: int = 42,
    conformal_alpha: float = 0.10,
    max_execution_seconds: float = 60.0,
) -> dict[str, Any]:
    """
    Evaluate all task-compatible XRisk estimators on one non-synthetic dataset.

    Preserves identical holdout/CV splits, train-only preprocessing, Stage 1 provenance,
    Stage 2 reliability warnings, and regression split-conformal intervals.
    """
    csv_text = spec["csv_text"]
    target_col = spec["target_column"]
    requested_task = spec.get("task_type", "auto")

    bench = run_model_benchmark(
        csv_text=csv_text,
        target_column=target_col,
        filename=spec.get("filename", f"{spec['dataset_id']}.csv"),
        task_type=requested_task,
        test_size=test_size,
        random_seed=random_seed,
        cv_folds=cv_folds,
        enable_cv=True,
        max_execution_seconds=max_execution_seconds,
    )

    headers, rows = parse_csv_text(csv_text)
    feature_columns, valid_rows, targets, resolved_task = validate_and_prepare_dataset(
        headers=headers,
        rows=rows,
        target_column=target_col,
        requested_task_type=requested_task,
    )
    x_train_raw, x_test_raw, y_train, y_test, _tr_idx, _te_idx = split_train_test(
        feature_rows=valid_rows,
        targets=targets,
        task_type=resolved_task,
        test_size=test_size,
        random_seed=random_seed,
    )

    warnings_list = assess_sample_and_imbalance_warnings(
        task_type=resolved_task,
        total_valid_rows=len(valid_rows),
        train_rows=len(x_train_raw),
        test_rows=len(x_test_raw),
        y_train=y_train,
        y_test=y_test,
    )
    if len(valid_rows) < PREFERRED_MIN_ROWS:
        warnings_list.append(
            {
                "code": "BELOW_PREFERRED_500_ROWS",
                "severity": "info",
                "message": (
                    f"Dataset contains {len(valid_rows)} usable rows (below the {PREFERRED_MIN_ROWS}-row "
                    "preferred empirical benchmark guideline)."
                ),
                "total_valid_rows": len(valid_rows),
            }
        )

    # Enrich succeeded regression candidates with Stage 2 conformal uncertainty evaluation
    candidates = bench["candidates"]
    if resolved_task == "regression":
        prep = TabularPreprocessor()
        x_train_enc = prep.fit_transform(x_train_raw, feature_columns)
        x_test_enc = prep.transform(x_test_raw)
        y_train_num = [float(v) for v in y_train]
        y_test_num = [float(v) for v in y_test]

        for cand in candidates:
            if cand.get("status") != "ok":
                continue
            ho_model = create_model(
                task_type="regression",
                model_type=cand["model_type"],
                random_state=random_seed,
            )
            ho_model.fit(x_train_enc, y_train_num)
            y_pred_test = ho_model.predict(x_test_enc)
            cand["conformal_uncertainty"] = compute_split_conformal_regression_uncertainty(
                x_train_raw=x_train_raw,
                y_train=y_train_num,
                feature_columns=feature_columns,
                model_type=cand["model_type"],
                random_seed=random_seed,
                alpha=conformal_alpha,
                y_test=y_test_num,
                y_pred_test=y_pred_test,
            )

    return {
        "dataset_id": spec["dataset_id"],
        "name": spec["name"],
        "domain": spec.get("domain", "General"),
        "source": spec["source"],
        "license": spec["license"],
        "dataset_origin": spec.get("dataset_origin", "user_supplied_csv"),
        "is_synthetic": False,
        "target_column": target_col,
        "target_definition": spec.get("target_definition", target_col),
        "meets_500_row_guideline": len(valid_rows) >= PREFERRED_MIN_ROWS,
        "dataset_limitations": list(spec.get("dataset_limitations") or []),
        "dataset_summary": bench["dataset_summary"],
        "validation_config": bench["validation_config"],
        "reliability_warnings": warnings_list,
        "candidates": candidates,
        "comparison_summary": bench["comparison_summary"],
        "provenance": bench["provenance"],
        "total_benchmark_time_ms": bench["total_benchmark_time_ms"],
    }


def run_real_world_validation_suite(
    *,
    user_datasets: list[dict[str, Any]] | None = None,
    include_bundled_offline: bool = True,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_seed: int = 42,
    conformal_alpha: float = 0.10,
    max_execution_seconds: float = 60.0,
) -> dict[str, Any]:
    """
    Execute reproducible offline validation over genuine non-synthetic datasets.

    If zero real-world datasets are provided/enabled, returns an honest
    `validation_status="pending_user_datasets"` report without fabricating outcomes.
    """
    specs: list[dict[str, Any]] = []
    if include_bundled_offline:
        specs.extend(list_offline_real_world_datasets())
    if user_datasets:
        for ds in user_datasets:
            if ds.get("is_synthetic", False):
                raise ValidationAPIError(
                    f"Dataset '{ds.get('dataset_id')}' is marked synthetic and cannot enter real-world validation."
                )
            specs.append(ds)

    if not specs:
        return {
            "report_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "validation_status": "pending_user_datasets",
            "genuine_empirical_validation_completed": False,
            "network_access_used": False,
            "built_in_demo_datasets_modified": False,
            "methodology": {
                "holdout_test_size": test_size,
                "cv_folds": cv_folds,
                "random_seed": random_seed,
                "conformal_alpha": conformal_alpha,
                "preprocessor_scope": "fit_per_training_split_only",
            },
            "datasets": [],
            "limitations": [
                "No real-world datasets were supplied for evaluation; empirical validation remains pending.",
            ],
        }

    evaluated = [
        evaluate_real_world_dataset(
            spec,
            test_size=test_size,
            cv_folds=cv_folds,
            random_seed=random_seed,
            conformal_alpha=conformal_alpha,
            max_execution_seconds=max_execution_seconds,
        )
        for spec in specs
    ]

    all_ok = all(
        any(c.get("status") == "ok" for c in ds["candidates"]) for ds in evaluated
    )
    return {
        "report_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_status": "completed" if all_ok else "completed_with_failures",
        "genuine_empirical_validation_completed": bool(evaluated and all_ok),
        "network_access_used": False,
        "built_in_demo_datasets_modified": False,
        "datasets_evaluated_count": len(evaluated),
        "methodology": {
            "holdout_test_size": test_size,
            "cv_folds": cv_folds,
            "random_seed": random_seed,
            "conformal_alpha": conformal_alpha,
            "classification_cv": "Stratified K-Fold with independent TabularPreprocessor per training fold",
            "regression_cv": "Seeded K-Fold with independent TabularPreprocessor per training fold",
            "regression_uncertainty": "Split-conformal residual quantile on held-out calibration partition (never in-sample training residuals)",
        },
        "datasets": evaluated,
        "scientific_disclosures": [
            "Observed scores reflect strictly the evaluated datasets under the recorded splits and hyperparameters; no model family is claimed universally best.",
            "Offline benchmark metrics do not alone establish clinical, financial, or operational production readiness.",
            "Built-in 12-sector synthetic demo datasets were excluded and remain unmodified.",
        ],
    }


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_cv(cand: dict[str, Any], key: str) -> str:
    entry = (cand.get("cv_metrics") or {}).get(key)
    if not isinstance(entry, dict) or entry.get("mean") is None:
        return "N/A"
    mean_v = float(entry["mean"])
    std_v = float(entry.get("std") or 0.0)
    return f"{mean_v:.4f} ± {std_v:.4f}"


def render_validation_csv(report: dict[str, Any]) -> str:
    """Render flat tabular CSV summary across all evaluated datasets and candidates."""
    buf = io.StringIO()
    fieldnames = [
        "dataset_id",
        "dataset_name",
        "dataset_origin",
        "is_synthetic",
        "task_type",
        "total_valid_rows",
        "raw_feature_count",
        "dataset_sha256",
        "split_fingerprint",
        "model_type",
        "model_name",
        "status",
        "ho_accuracy",
        "ho_precision_macro",
        "ho_recall_macro",
        "ho_f1_macro",
        "ho_roc_auc",
        "ho_pr_auc",
        "ho_brier_score",
        "ho_ece",
        "ho_mce",
        "cv_f1_macro_mean",
        "cv_roc_auc_mean",
        "ho_mae",
        "ho_mse",
        "ho_rmse",
        "ho_r2",
        "cv_r2_mean",
        "conformal_status",
        "conformal_half_width",
        "conformal_holdout_coverage",
        "holdout_train_time_ms",
        "holdout_inference_time_ms",
        "error",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    for ds in report.get("datasets") or []:
        ds_sum = ds.get("dataset_summary") or {}
        prov = ds.get("provenance") or {}
        v_cfg = ds.get("validation_config") or {}
        for cand in ds.get("candidates") or []:
            ho = cand.get("holdout_metrics") or {}
            cvm = cand.get("cv_metrics") or {}
            conf = cand.get("conformal_uncertainty") or {}
            writer.writerow(
                {
                    "dataset_id": ds.get("dataset_id"),
                    "dataset_name": ds.get("name"),
                    "dataset_origin": ds.get("dataset_origin"),
                    "is_synthetic": ds.get("is_synthetic"),
                    "task_type": prov.get("split_config", {}).get("strategy") or ds.get("task_type"),
                    "total_valid_rows": ds_sum.get("total_valid_rows"),
                    "raw_feature_count": ds_sum.get("raw_feature_count"),
                    "dataset_sha256": prov.get("dataset_sha256"),
                    "split_fingerprint": v_cfg.get("split_fingerprint"),
                    "model_type": cand.get("model_type"),
                    "model_name": cand.get("model_name"),
                    "status": cand.get("status"),
                    "ho_accuracy": ho.get("accuracy"),
                    "ho_precision_macro": ho.get("precision_macro"),
                    "ho_recall_macro": ho.get("recall_macro"),
                    "ho_f1_macro": ho.get("f1_macro"),
                    "ho_roc_auc": ho.get("roc_auc"),
                    "ho_pr_auc": ho.get("pr_auc"),
                    "ho_brier_score": ho.get("brier_score"),
                    "ho_ece": ho.get("ece"),
                    "ho_mce": ho.get("mce"),
                    "cv_f1_macro_mean": (cvm.get("f1_macro") or {}).get("mean"),
                    "cv_roc_auc_mean": (cvm.get("roc_auc") or {}).get("mean"),
                    "ho_mae": ho.get("mae"),
                    "ho_mse": ho.get("mse"),
                    "ho_rmse": ho.get("rmse"),
                    "ho_r2": ho.get("r2"),
                    "cv_r2_mean": (cvm.get("r2") or {}).get("mean"),
                    "conformal_status": conf.get("status"),
                    "conformal_half_width": conf.get("interval_half_width"),
                    "conformal_holdout_coverage": conf.get("empirical_holdout_coverage"),
                    "holdout_train_time_ms": cand.get("holdout_train_time_ms"),
                    "holdout_inference_time_ms": cand.get("holdout_inference_time_ms"),
                    "error": cand.get("error", ""),
                }
            )
    return buf.getvalue()


def render_validation_markdown(report: dict[str, Any]) -> str:
    """Render concise academic Markdown validation summary."""
    lines: list[str] = [
        "# XRisk — Real-World Empirical Validation Report",
        "",
        f"- **Generated At:** `{report.get('generated_at')}`",
        f"- **Validation Status:** `{report.get('validation_status')}`",
        f"- **Genuine Real-World Validation Completed:** `{report.get('genuine_empirical_validation_completed')}`",
        f"- **Network Access Used:** `{report.get('network_access_used')}`",
        "",
    ]

    datasets = report.get("datasets") or []
    if not datasets:
        lines.append(
            "> Empirical validation is currently **pending**: supply one or more non-synthetic CSV datasets via `--csv`."
        )
        return "\n".join(lines)

    lines.extend(
        [
            "## 1. Methodology & Reproducibility Controls",
            "",
            "- Identical frozen train/holdout split (`80% / 20%`, deterministic seed) and deterministic K-Fold / Stratified K-Fold CV partitions shared across all candidates.",
            "- `TabularPreprocessor` is fitted strictly inside each training split/fold (never on validation/test rows).",
            "- Dataset SHA-256 hashes, split fingerprints, hyperparameters, calibration metrics (ECE/MCE, Brier, PR-AUC), and regression split-conformal intervals recorded without fabricating missing values.",
            "",
            "## 2. Evaluated Real-World Datasets",
            "",
        ]
    )

    for ds in datasets:
        ds_sum = ds.get("dataset_summary") or {}
        v_cfg = ds.get("validation_config") or {}
        prov = ds.get("provenance") or {}
        is_cls = ds["candidates"] and "accuracy" in (ds["candidates"][0].get("holdout_metrics") or {})

        lines.extend(
            [
                f"### {ds['name']} (`{ds['dataset_id']}`)",
                f"- **Origin / Synthetic:** `{ds['dataset_origin']}` (`is_synthetic={ds['is_synthetic']}`)",
                f"- **Source:** {ds['source']}",
                f"- **License:** {ds['license']}",
                f"- **Rows / Features:** `{ds_sum.get('total_valid_rows')}` usable rows (`{ds_sum.get('holdout_train_rows')}` train / `{ds_sum.get('holdout_test_rows')}` holdout), `{ds_sum.get('raw_feature_count')}` raw features (`{ds_sum.get('encoded_feature_count')}` encoded), `>=500` guideline: `{ds.get('meets_500_row_guideline')}`",
                f"- **Target Definition (`{ds['target_column']}`):** {ds['target_definition']}",
                f"- **Provenance:** `sha256={prov.get('dataset_sha256', '')[:16]}...`, `split_fingerprint={v_cfg.get('split_fingerprint')}`, `cv={v_cfg.get('cv_strategy')} ({v_cfg.get('effective_cv_folds')} folds)`",
                "",
            ]
        )

        if is_cls:
            lines.append(
                "| Model | Status | HO Acc | HO Prec | HO Rec | HO F1 | ROC-AUC | PR-AUC | Brier | ECE | MCE | CV F1 (Mean ± Std) | Train ms |"
            )
            lines.append(
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
            for c in ds["candidates"]:
                ho = c.get("holdout_metrics") or {}
                lines.append(
                    f"| `{c['model_name']}` | `{c['status']}` | {_fmt_num(ho.get('accuracy'))} | "
                    f"{_fmt_num(ho.get('precision_macro'))} | {_fmt_num(ho.get('recall_macro'))} | "
                    f"{_fmt_num(ho.get('f1_macro'))} | {_fmt_num(ho.get('roc_auc'))} | "
                    f"{_fmt_num(ho.get('pr_auc'))} | {_fmt_num(ho.get('brier_score'))} | "
                    f"{_fmt_num(ho.get('ece'))} | {_fmt_num(ho.get('mce'))} | "
                    f"{_fmt_cv(c, 'f1_macro')} | {_fmt_num(c.get('holdout_train_time_ms'), 2)} |"
                )
        else:
            lines.append(
                "| Model | Status | HO MAE | HO MSE | HO RMSE | HO R² | CV R² (Mean ± Std) | Conformal 90% Half-Width | Holdout Coverage | Train ms |"
            )
            lines.append(
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
            for c in ds["candidates"]:
                ho = c.get("holdout_metrics") or {}
                conf = c.get("conformal_uncertainty") or {}
                hw = f"±{_fmt_num(conf.get('interval_half_width'), 2)}" if conf.get("status") == "ok" else "N/A"
                cov = _fmt_num(conf.get("empirical_holdout_coverage")) if conf.get("status") == "ok" else "N/A"
                lines.append(
                    f"| `{c['model_name']}` | `{c['status']}` | {_fmt_num(ho.get('mae'))} | "
                    f"{_fmt_num(ho.get('mse'))} | {_fmt_num(ho.get('rmse'))} | {_fmt_num(ho.get('r2'))} | "
                    f"{_fmt_cv(c, 'r2')} | {hw} | {cov} | {_fmt_num(c.get('holdout_train_time_ms'), 2)} |"
                )
        lines.append("")

        lims = list(ds.get("dataset_limitations") or [])
        for w in ds.get("reliability_warnings") or []:
            lims.append(f"[{w['code']}] {w['message']}")
        if lims:
            lines.append("**Dataset Notes & Warnings:**")
            for note in lims:
                lines.append(f"- {note}")
            lines.append("")

    lines.extend(["## 3. Scientific Limitations & Interpretation Scope", ""])
    for disc in report.get("scientific_disclosures") or []:
        lines.append(f"- {disc}")
    return "\n".join(lines) + "\n"


def write_validation_reports(
    report: dict[str, Any],
    *,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write machine-readable JSON, CSV, and Markdown reports to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "real_world_validation_report.json"
    csv_path = out / "real_world_validation_summary.csv"
    md_path = out / "real_world_validation_summary.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path.write_text(render_validation_csv(report), encoding="utf-8")
    md_path.write_text(render_validation_markdown(report), encoding="utf-8")

    return {"json": json_path, "csv": csv_path, "markdown": md_path}
