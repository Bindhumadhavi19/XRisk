"""
Offline CLI runner for XRisk Stage 3 Real-World Empirical Validation.

Evaluates genuine local offline public datasets (no network downloads) plus any
optional user-supplied CSV files (`--csv`), writing reproducible JSON, CSV, and
Markdown reports without touching built-in synthetic demo datasets or MongoDB history.

Examples:
    python backend/run_real_world_validation.py
    python backend/run_real_world_validation.py --csv path/to/data.csv --target outcome --task classification
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.real_world_validation import (  # noqa: E402
    load_user_csv_dataset_spec,
    run_real_world_validation_suite,
    write_validation_reports,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible offline real-world validation for XRisk estimators."
    )
    parser.add_argument(
        "--csv",
        action="append",
        default=[],
        help="Optional local non-synthetic CSV file path to evaluate (repeatable).",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Target column matching each --csv file (or single shared column name).",
    )
    parser.add_argument(
        "--task",
        default="auto",
        choices=["auto", "classification", "regression"],
        help="Task type for supplied --csv files (default: auto).",
    )
    parser.add_argument(
        "--no-bundled",
        action="store_true",
        help="Skip bundled offline sklearn datasets and evaluate only supplied --csv inputs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds 2..5 (default: 5).")
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "documentation" / "ml"),
        help="Directory for JSON, CSV, and Markdown output reports.",
    )

    args = parser.parse_args(argv)
    user_specs = []
    for idx, csv_path in enumerate(args.csv):
        if not args.target:
            parser.error("--target is required when --csv is specified.")
        target_col = args.target[idx] if idx < len(args.target) else args.target[-1]
        user_specs.append(
            load_user_csv_dataset_spec(
                csv_path=csv_path,
                target_column=target_col,
                task_type=args.task,
            )
        )

    report = run_real_world_validation_suite(
        user_datasets=user_specs,
        include_bundled_offline=not args.no_bundled,
        random_seed=args.seed,
        cv_folds=args.cv_folds,
    )
    paths = write_validation_reports(report, output_dir=args.output_dir)
    print(f"Validation status: {report['validation_status']}")
    print(f"JSON report:       {paths['json']}")
    print(f"CSV summary:       {paths['csv']}")
    print(f"Markdown summary:  {paths['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
