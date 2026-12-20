"""
Prediction and Dataset Library routes.

Thin route definitions that enforce JWT authentication and rate limits,
then dispatch to `prediction_controller`.
"""

from flask import Blueprint, current_app

from app.api.v1.controllers import prediction_controller
from app.auth.decorators import require_auth
from app.extensions import limiter

prediction_bp = Blueprint("predictions", __name__)


@prediction_bp.get("/datasets")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_DATASETS", "60 per minute"),
    scope="datasets",
)
def list_datasets_route():
    return prediction_controller.list_datasets()


@prediction_bp.post("/datasets")
@prediction_bp.post("/datasets/import")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_DATASETS", "60 per minute"),
    scope="datasets",
)
def import_dataset_route():
    return prediction_controller.import_dataset()


@prediction_bp.get("/datasets/<string:dataset_id>")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_DATASETS", "60 per minute"),
    scope="datasets",
)
def get_dataset_route(dataset_id: str):
    return prediction_controller.get_dataset(dataset_id)


@prediction_bp.delete("/datasets/<string:dataset_id>")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_DATASETS", "60 per minute"),
    scope="datasets",
)
def delete_dataset_route(dataset_id: str):
    return prediction_controller.delete_dataset(dataset_id)


@prediction_bp.post("/datasets/preview-url")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_DATASETS", "60 per minute"),
    scope="datasets",
)
def preview_url_route():
    return prediction_controller.preview_url()


@prediction_bp.post("/predictions/run")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_PREDICT", "30 per minute"),
    scope="predict",
)
def run_prediction_route():
    return prediction_controller.run_prediction()


@prediction_bp.post("/predict")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_PREDICT", "30 per minute"),
    scope="predict",
)
def predict_alias_route():
    return prediction_controller.run_prediction()


@prediction_bp.post("/predictions/benchmark")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_PREDICT", "30 per minute"),
    scope="predict",
)
def run_benchmark_route():
    return prediction_controller.run_benchmark()


@prediction_bp.get("/predictions/history")
@require_auth
def list_prediction_history_route():
    return prediction_controller.list_prediction_history()


@prediction_bp.get("/predictions/history/<string:prediction_id>")
@require_auth
def get_prediction_history_record_route(prediction_id: str):
    return prediction_controller.get_prediction_history_record(prediction_id)


@prediction_bp.delete("/predictions/history/<string:prediction_id>")
@require_auth
def delete_prediction_history_record_route(prediction_id: str):
    return prediction_controller.delete_prediction_history_record(prediction_id)


@prediction_bp.delete("/predictions/history")
@require_auth
def clear_prediction_history_route():
    return prediction_controller.clear_prediction_history()


@prediction_bp.get("/predictions/benchmarks")
@require_auth
def list_benchmarks_route():
    return prediction_controller.list_benchmarks()


@prediction_bp.get("/predictions/benchmarks/<string:benchmark_id>")
@require_auth
def get_benchmark_record_route(benchmark_id: str):
    return prediction_controller.get_benchmark_record(benchmark_id)


@prediction_bp.delete("/predictions/benchmarks/<string:benchmark_id>")
@require_auth
def delete_benchmark_record_route(benchmark_id: str):
    return prediction_controller.delete_benchmark_record(benchmark_id)


@prediction_bp.post("/predictions/xai-stability")
@require_auth
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_PREDICT", "30 per minute"),
    scope="predict",
)
def run_xai_stability_route():
    return prediction_controller.run_xai_stability()
