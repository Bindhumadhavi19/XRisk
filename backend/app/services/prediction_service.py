"""
Prediction and dataset library service.

Encapsulates local CSV uploads, SSRF-protected remote CSV URL imports,
the 12-sector Dataset Library (including persistent user-imported datasets),
and the ML training, evaluation, prediction, and explainability workflow.
Coordinates persistence of prediction summaries into the MongoDB 'prediction_history' collection.
"""

from datetime import datetime, timezone
import math
from typing import Any
import uuid

from flask import current_app, has_app_context

from app.errors.exceptions import NotFoundAPIError
from app.ml.benchmarking import DEFAULT_CV_FOLDS, run_model_benchmark
from app.ml.library import (
    delete_imported_dataset,
    get_library_dataset,
    import_dataset_to_library,
    list_library_datasets,
    list_sectors_summary,
    load_library_dataset_csv,
    normalize_sector_name,
)
from app.ml.pipeline import (
    run_explainability_stability_diagnostic,
    run_tabular_risk_pipeline,
)
from app.ml.url_fetcher import DEFAULT_URL_MAX_BYTES, fetch_csv_from_url
from app.repositories.benchmark_repository import BenchmarkRepository
from app.repositories.prediction_repository import PredictionRepository


class PredictionService:
    """Service layer coordinating dataset sources, persistent imports, tabular risk runs, and prediction history."""

    def __init__(
        self,
        repository: PredictionRepository | None = None,
        benchmark_repository: BenchmarkRepository | None = None,
    ) -> None:
        self._repository = repository
        self._benchmark_repository = benchmark_repository

    @property
    def repository(self) -> PredictionRepository:
        if self._repository is None:
            self._repository = PredictionRepository()
        return self._repository

    @property
    def benchmark_repository(self) -> BenchmarkRepository:
        if self._benchmark_repository is None:
            self._benchmark_repository = BenchmarkRepository()
        return self._benchmark_repository

    def list_datasets(self, *, user_id: str | None = None) -> list[dict[str, Any]]:
        return list_library_datasets(user_id=user_id)

    def list_sectors(
        self, datasets: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        return list_sectors_summary(datasets)

    def get_dataset_details(
        self, dataset_id: str, *, user_id: str | None = None
    ) -> dict[str, Any]:
        return get_library_dataset(dataset_id, user_id=user_id)

    def delete_dataset(
        self, dataset_id: str, *, user_id: str | None = None
    ) -> dict[str, Any]:
        return delete_imported_dataset(dataset_id, user_id=user_id)

    def preview_csv_url(
        self, csv_url: str, *, max_bytes: int = DEFAULT_URL_MAX_BYTES
    ) -> dict[str, Any]:
        fetched = fetch_csv_from_url(csv_url, max_bytes=max_bytes)
        return {
            "url": fetched["url"],
            "filename": fetched["filename"],
            "headers": fetched["headers"],
            "row_count": fetched["row_count"],
            "column_count": fetched["column_count"],
            "preview_rows": fetched["preview_rows"],
            "suggested_target": fetched["suggested_target"],
        }

    def import_dataset(
        self,
        *,
        name: str,
        sector: str,
        description: str = "",
        target_column: str = "",
        task_type: str = "auto",
        csv_bytes: bytes | None = None,
        csv_text: str | None = None,
        csv_url: str | None = None,
        filename: str = "dataset.csv",
        max_bytes: int = DEFAULT_URL_MAX_BYTES,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        origin = "uploaded"
        source_url = None
        if csv_url:
            fetched = fetch_csv_from_url(csv_url, max_bytes=max_bytes)
            csv_text = fetched["csv_text"]
            if filename == "dataset.csv" or not filename:
                filename = fetched["filename"]
            origin = "external_url"
            source_url = csv_url

        return import_dataset_to_library(
            name=name,
            sector=sector,
            description=description,
            target_column=target_column,
            task_type=task_type,
            csv_bytes=csv_bytes,
            csv_text=csv_text,
            filename=filename,
            origin=origin,
            source_url=source_url,
            owner_id=user_id,
        )

    def _build_history_document(
        self, result: dict[str, Any], prediction_id: str, *, user_id: str | None = None
    ) -> dict[str, Any]:
        """
        Build a compact, structured summary of the prediction run for MongoDB persistence.
        Preserves critical metadata, primary prediction, and holdout evaluation while omitting
        heavy raw CSV content or unbounded arrays.
        """
        source_meta = result.get("dataset_source") or {}
        dataset_info = {
            "dataset_id": source_meta.get("dataset_id"),
            "dataset_name": source_meta.get("dataset_name")
            or source_meta.get("filename")
            or "Custom Dataset",
            "filename": source_meta.get("filename", "dataset.csv"),
            "source_type": source_meta.get("source_type", "upload"),
            "sector": source_meta.get("sector", "Other / Custom"),
            "origin": source_meta.get("origin", "built_in"),
            "is_synthetic": bool(source_meta.get("is_synthetic", False)),
        }

        model_info = {
            "name": result.get("model", {}).get("name", "Unknown Estimator"),
            "family": result.get("model", {}).get("family", "linear"),
            "task_type": result.get("task_type", "classification"),
            "target_column": result.get("target_column", ""),
            "positive_class": result.get("metrics", {}).get("positive_class"),
            "classes": result.get("model", {}).get("classes", []),
        }

        predictions = result.get("predictions") or []
        primary = result.get("primary_prediction") or (predictions[0] if predictions else {})
        input_feats = primary.get("input_features") or {}
        primary_prediction = {
            "row_index": primary.get("row_index", 0),
            "input_summary": {k: v for k, v in list(input_feats.items())[:8]},
            "input_features": {k: v for k, v in list(input_feats.items())[:12]},
            "predicted_value": primary.get("predicted_class", primary.get("predicted_value")),
            "predicted_label": str(
                primary.get("predicted_class", primary.get("predicted_value"))
                if primary.get("predicted_value") is not None or primary.get("predicted_class") is not None
                else ""
            ),
            "probabilities": primary.get("probabilities", {}),
            "risk_assessment": primary.get("risk_assessment", {}),
            "top_contributions": (primary.get("top_factors") or primary.get("feature_contributions") or [])[:8],
            "top_factors": (primary.get("top_factors") or primary.get("feature_contributions") or [])[:8],
            "prediction_interval": primary.get("prediction_interval"),
            "shap_explanation": primary.get("shap_explanation"),
            "lime_explanation": primary.get("lime_explanation"),
        }

        explanation_obj = result.get("explanation") or {}
        feature_importances = (
            explanation_obj.get("feature_importances")
            or result.get("feature_importances")
            or []
        )[:12]

        shap_raw = explanation_obj.get("shap")
        compact_shap = None
        if isinstance(shap_raw, dict):
            compact_shap = {
                **shap_raw,
                "global_importances": (shap_raw.get("global_importances") or [])[:12],
            }

        explanation_summary = {
            "method": explanation_obj.get("method", "standardized_model_coefficients"),
            "available_methods": explanation_obj.get(
                "available_methods", ["standardized_model_coefficients"]
            ),
            "shap": compact_shap,
            "lime": explanation_obj.get("lime"),
        }

        sample_predictions = [
            {
                "row_index": p.get("row_index", i),
                "predicted_class": p.get("predicted_class"),
                "predicted_value": p.get("predicted_class", p.get("predicted_value")),
                "actual_class": p.get("actual_class"),
                "probabilities": p.get("probabilities", {}),
                "risk_assessment": p.get("risk_assessment", {}),
                "top_factors": (p.get("top_factors") or [])[:6],
                "shap_explanation": p.get("shap_explanation"),
                "input_features": {
                    k: v for k, v in list((p.get("input_features") or {}).items())[:8]
                },
            }
            for i, p in enumerate(predictions[:15])
        ]

        eval_details = result.get("evaluation_details") or {}
        holdout_evaluation = {
            "metrics": result.get("metrics", {}),
            "risk_distribution": eval_details.get("risk_distribution", {}),
            "confusion_matrix": eval_details.get("confusion_matrix"),
            "roc_curve": eval_details.get("roc_curve"),
            "pr_curve": eval_details.get("pr_curve"),
            "calibration_bins": eval_details.get("calibration_bins"),
            "calibration_summary": eval_details.get("calibration_summary"),
            "reliability_warnings": eval_details.get("reliability_warnings"),
            "conformal_uncertainty": eval_details.get("conformal_uncertainty"),
            "scatter_sample": eval_details.get("scatter_sample"),
            "residual_histogram": eval_details.get("residual_histogram"),
            "total_holdout_instances": len(predictions),
            "predictions_sample": sample_predictions,
        }

        return {
            "prediction_id": prediction_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sector": source_meta.get("sector", "Other / Custom"),
            "dataset_info": dataset_info,
            "model_info": model_info,
            "primary_prediction": primary_prediction,
            "feature_importances": feature_importances,
            "explanation_summary": explanation_summary,
            "holdout_evaluation": holdout_evaluation,
            "provenance": result.get("provenance"),
            "user_id": user_id,
        }

    def _resolve_dataset_source(
        self,
        *,
        csv_text: str | None,
        csv_url: str | None,
        dataset_id: str | None,
        sector: str | None,
        filename: str,
        user_id: str | None,
    ) -> tuple[str | None, str, str | None, dict[str, Any]]:
        resolved_sector = normalize_sector_name(sector) if sector else "Other / Custom"
        resolved_dataset_id: str | None = None
        source_meta: dict[str, Any] = {
            "source_type": "upload",
            "filename": filename,
            "sector": resolved_sector,
        }

        if dataset_id and dataset_id.strip():
            entry, loaded_csv = load_library_dataset_csv(
                dataset_id.strip(), user_id=user_id
            )
            csv_text = loaded_csv
            filename = entry["filename"]
            resolved_dataset_id = entry["id"]
            source_meta = {
                "source_type": "library",
                "dataset_id": entry["id"],
                "dataset_name": entry["name"],
                "sector": entry["sector"],
                "filename": entry["filename"],
                "origin": entry.get("origin", "built_in"),
                "is_synthetic": bool(entry.get("is_synthetic", False)),
            }
        elif csv_url and csv_url.strip():
            fetched = fetch_csv_from_url(csv_url.strip())
            csv_text = fetched["csv_text"]
            filename = fetched["filename"]
            source_meta = {
                "source_type": "url",
                "url": fetched["url"],
                "filename": fetched["filename"],
                "sector": resolved_sector,
            }

        return csv_text, filename, resolved_dataset_id, source_meta

    def run_prediction(
        self,
        *,
        target_column: str,
        csv_bytes: bytes | None = None,
        csv_text: str | None = None,
        csv_url: str | None = None,
        dataset_id: str | None = None,
        sector: str | None = None,
        filename: str = "dataset.csv",
        task_type: str = "auto",
        model_type: str | None = None,
        test_size: float = 0.2,
        random_seed: int = 42,
        max_predictions: int = 25,
        input_record: dict[str, Any] | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        csv_text, filename, resolved_dataset_id, source_meta = (
            self._resolve_dataset_source(
                csv_text=csv_text,
                csv_url=csv_url,
                dataset_id=dataset_id,
                sector=sector,
                filename=filename,
                user_id=user_id,
            )
        )

        result = run_tabular_risk_pipeline(
            target_column=target_column,
            csv_bytes=csv_bytes,
            csv_text=csv_text,
            filename=filename,
            task_type=task_type,
            model_type=model_type,
            test_size=test_size,
            random_seed=random_seed,
            max_predictions=max_predictions,
            dataset_id=resolved_dataset_id,
            input_record=input_record,
        )
        result["dataset_source"] = source_meta

        prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
        result["prediction_id"] = prediction_id

        # Non-blocking persistence: failure in MongoDB must never break a valid prediction
        try:
            doc = self._build_history_document(result, prediction_id, user_id=user_id)
            self.repository.save_prediction(doc)
            result["persisted"] = True
        except Exception as exc:
            if has_app_context():
                current_app.logger.warning(
                    "MongoDB prediction persistence failed (%s)",
                    exc.__class__.__name__,
                )
            result["persisted"] = False

        return result

    def run_benchmark(
        self,
        *,
        target_column: str,
        csv_bytes: bytes | None = None,
        csv_text: str | None = None,
        csv_url: str | None = None,
        dataset_id: str | None = None,
        sector: str | None = None,
        filename: str = "dataset.csv",
        task_type: str = "auto",
        test_size: float = 0.2,
        random_seed: int = 42,
        cv_folds: int = DEFAULT_CV_FOLDS,
        candidate_models: list[str] | None = None,
        enable_cv: bool = True,
        save_summary: bool = True,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Run standalone multi-model benchmark and optionally persist compact summary."""
        csv_text, filename, _resolved_id, source_meta = self._resolve_dataset_source(
            csv_text=csv_text,
            csv_url=csv_url,
            dataset_id=dataset_id,
            sector=sector,
            filename=filename,
            user_id=user_id,
        )

        result = run_model_benchmark(
            target_column=target_column,
            csv_bytes=csv_bytes,
            csv_text=csv_text,
            filename=filename,
            task_type=task_type,
            test_size=test_size,
            random_seed=random_seed,
            cv_folds=cv_folds,
            candidate_models=candidate_models,
            enable_cv=enable_cv,
        )
        benchmark_id = f"bench_{uuid.uuid4().hex[:12]}"
        result["benchmark_id"] = benchmark_id
        result["dataset_source"] = source_meta

        if save_summary:
            try:
                compact_doc = {
                    "benchmark_id": benchmark_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "user_id": user_id,
                    "sector": source_meta.get("sector", "Other / Custom"),
                    "task_type": result.get("task_type"),
                    "target_column": result.get("target_column"),
                    "dataset_source": source_meta,
                    "dataset_summary": result.get("dataset_summary", {}),
                    "validation_config": result.get("validation_config", {}),
                    "candidates": result.get("candidates", []),
                    "comparison_summary": result.get("comparison_summary", {}),
                    "total_benchmark_time_ms": result.get("total_benchmark_time_ms"),
                    "provenance": result.get("provenance"),
                }
                self.benchmark_repository.save_benchmark(compact_doc)
                result["persisted"] = True
            except Exception as exc:
                if has_app_context():
                    current_app.logger.warning(
                        "MongoDB benchmark summary persistence failed (%s)",
                        exc.__class__.__name__,
                    )
                result["persisted"] = False
        else:
            result["persisted"] = False

        return result

    def list_benchmarks(
        self,
        *,
        page: int = 1,
        limit: int = 20,
        sector: str | None = None,
        user_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """List paginated benchmark history scoped to user_id and optional sector."""
        items, total = self.benchmark_repository.list_benchmarks(
            page=page, limit=limit, sector=sector, user_id=user_id
        )
        meta = {
            "page": page,
            "limit": limit,
            "total": total,
            "pages": max(1, math.ceil(total / limit)) if total > 0 else 1,
            "sector": sector,
        }
        return items, meta

    def get_benchmark_record(
        self, benchmark_id: str, *, user_id: str | None = None
    ) -> dict[str, Any]:
        """Retrieve a single benchmark run record scoped to user_id."""
        record = self.benchmark_repository.get_by_benchmark_id(
            benchmark_id, user_id=user_id
        )
        if record is None:
            raise NotFoundAPIError(
                f"Benchmark record '{benchmark_id}' not found.",
                details={"benchmark_id": "No matching benchmark record exists."},
            )
        return record

    def delete_benchmark_record(
        self, benchmark_id: str, *, user_id: str | None = None
    ) -> bool:
        """Delete a single benchmark run record scoped to user_id."""
        deleted = self.benchmark_repository.delete_by_benchmark_id(
            benchmark_id, user_id=user_id
        )
        if not deleted:
            raise NotFoundAPIError(
                f"Benchmark record '{benchmark_id}' not found.",
                details={"benchmark_id": "No matching benchmark record exists."},
            )
        return True

    def run_xai_stability_diagnostic(
        self,
        *,
        target_column: str,
        csv_bytes: bytes | None = None,
        csv_text: str | None = None,
        csv_url: str | None = None,
        dataset_id: str | None = None,
        sector: str | None = None,
        filename: str = "dataset.csv",
        task_type: str = "auto",
        model_type: str | None = None,
        test_size: float = 0.2,
        random_seed: int = 42,
        input_record: dict[str, Any] | None = None,
        n_seeds: int = 3,
        top_k: int = 5,
        lime_num_samples: int | None = None,
        max_execution_seconds: float | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Run bounded on-demand SHAP/LIME stability diagnostic scoped to user access."""
        csv_text, filename, _resolved_id, source_meta = self._resolve_dataset_source(
            csv_text=csv_text,
            csv_url=csv_url,
            dataset_id=dataset_id,
            sector=sector,
            filename=filename,
            user_id=user_id,
        )
        diag = run_explainability_stability_diagnostic(
            target_column=target_column,
            csv_bytes=csv_bytes,
            csv_text=csv_text,
            filename=filename,
            task_type=task_type,
            model_type=model_type,
            test_size=test_size,
            random_seed=random_seed,
            input_record=input_record,
            n_seeds=n_seeds,
            top_k=top_k,
            lime_num_samples=lime_num_samples,
            max_execution_seconds=max_execution_seconds,
        )
        diag["dataset_source"] = source_meta
        return diag

    def list_prediction_history(
        self,
        *,
        page: int = 1,
        limit: int = 20,
        sector: str | None = None,
        user_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """List paginated prediction history with optional sector and user filter."""
        items, total = self.repository.list_predictions(
            page=page, limit=limit, sector=sector, user_id=user_id
        )
        meta = {
            "page": page,
            "limit": limit,
            "total": total,
            "pages": max(1, math.ceil(total / limit)) if total > 0 else 1,
            "sector": sector,
        }
        return items, meta

    def get_prediction_record(
        self, prediction_id: str, *, user_id: str | None = None
    ) -> dict[str, Any]:
        """Retrieve a single prediction history record by prediction_id."""
        record = self.repository.get_by_prediction_id(prediction_id, user_id=user_id)
        if record is None:
            raise NotFoundAPIError(
                f"Prediction record '{prediction_id}' not found.",
                details={"prediction_id": "No matching prediction record exists."},
            )
        return record

    def delete_prediction_record(
        self, prediction_id: str, *, user_id: str | None = None
    ) -> bool:
        """Delete a single prediction history record by prediction_id."""
        deleted = self.repository.delete_by_prediction_id(
            prediction_id, user_id=user_id
        )
        if not deleted:
            raise NotFoundAPIError(
                f"Prediction record '{prediction_id}' not found.",
                details={"prediction_id": "No matching prediction record exists."},
            )
        return True

    def clear_prediction_history(
        self, sector: str | None = None, *, user_id: str | None = None
    ) -> int:
        """Clear prediction history, optionally scoped by sector and user_id."""
        return self.repository.clear_history(sector=sector, user_id=user_id)
