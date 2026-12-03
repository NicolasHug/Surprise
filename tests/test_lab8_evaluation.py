"""Verification tests for Lab 8 evaluation metrics and fold consistency."""

import math
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lab8.evaluate_recommenders import (
    compute_metrics,
    evaluate_models_on_dataset,
    format_markdown_report,
    REPO_ROOT,
    resolve_safe_output_dir,
    summarize_folds,
)
from surprise import Prediction


def test_compute_metrics_matches_exact_formulas():
    """Verify RMSE, MAE, and impossible count calculations."""
    preds = [
        Prediction("u1", "i1", 4.0, 3.0, {"was_impossible": False}),
        Prediction("u2", "i2", 2.0, 4.0, {"was_impossible": True}),
    ]
    metrics = compute_metrics(preds, expected_count=2)

    expected_rmse = math.sqrt((1.0**2 + (-2.0) ** 2) / 2.0)
    expected_mae = (1.0 + 2.0) / 2.0

    assert metrics["n_predictions"] == 2
    assert metrics["impossible_count"] == 1
    assert math.isclose(metrics["rmse"], expected_rmse, abs_tol=1e-12)
    assert math.isclose(metrics["mae"], expected_mae, abs_tol=1e-12)


def test_evaluate_models_uses_identical_folds(u1_ml100k, pkf):
    """Verify SVD and KNNBasic evaluate identical train/test counts on u1_ml100k."""
    results = evaluate_models_on_dataset(u1_ml100k, pkf)

    assert len(results["folds"]) == 1
    fold_meta = results["folds"][0]
    svd_fold = results["per_model_folds"]["SVD"][0]
    knn_fold = results["per_model_folds"]["KNNBasic"][0]

    assert svd_fold["n_predictions"] == fold_meta["test_ratings"]
    assert knn_fold["n_predictions"] == fold_meta["test_ratings"]
    assert (
        results["summaries"]["SVD"]["total_test_ratings"] == fold_meta["test_ratings"]
    )
    assert (
        results["summaries"]["KNNBasic"]["total_test_ratings"]
        == fold_meta["test_ratings"]
    )

    report = {
        "environment": {
            "git_commit_sha": "test-sha",
            "python_version": "3.12",
            "platform": "test",
            "surprise_version": "1.1.5",
            "surprise_file": "surprise/__init__.py",
            "loaded_from_repo_checkout": True,
            "numpy_version": "test",
            "scipy_version": "test",
            "joblib_version": "test",
        },
        "results": results,
    }
    markdown = format_markdown_report(report)
    assert "SVD" in markdown and "KNNBasic" in markdown


def test_summarize_folds_aggregates_multi_fold_metrics():
    """Verify multi-fold mean, population/sample std, counts, and runtime sums."""
    fold_results = [
        {
            "n_predictions": 100,
            "rmse": 0.90,
            "mae": 0.70,
            "impossible_count": 2,
            "fit_time_sec": 1.25,
            "test_time_sec": 0.30,
        },
        {
            "n_predictions": 150,
            "rmse": 1.10,
            "mae": 0.90,
            "impossible_count": 5,
            "fit_time_sec": 1.75,
            "test_time_sec": 0.45,
        },
    ]
    summary = summarize_folds(fold_results)

    assert summary["n_folds"] == 2
    assert summary["total_test_ratings"] == 250
    assert summary["total_impossible_predictions"] == 7
    assert math.isclose(summary["rmse_mean"], 1.00, abs_tol=1e-12)
    assert math.isclose(summary["rmse_std_ddof0"], 0.10, abs_tol=1e-12)
    assert math.isclose(
        summary["rmse_std_ddof1"], math.sqrt(0.02), abs_tol=1e-12
    )
    assert math.isclose(summary["mae_mean"], 0.80, abs_tol=1e-12)
    assert math.isclose(summary["mae_std_ddof0"], 0.10, abs_tol=1e-12)
    assert math.isclose(
        summary["mae_std_ddof1"], math.sqrt(0.02), abs_tol=1e-12
    )
    assert math.isclose(summary["total_fit_time_sec"], 3.00, abs_tol=1e-12)
    assert math.isclose(summary["total_test_time_sec"], 0.75, abs_tol=1e-12)


def test_resolve_safe_output_dir_validates_repo_root():
    """Output directory defaults inside repo root and rejects outside paths."""
    resolved = resolve_safe_output_dir("lab8-reports")
    assert resolved == (REPO_ROOT.resolve() / "lab8-reports")

    with pytest.raises(ValueError, match="outside repository root"):
        resolve_safe_output_dir("../outside-reports")

    with pytest.raises(ValueError, match="outside repository root"):
        resolve_safe_output_dir(str(REPO_ROOT.resolve().parent / "outside-reports"))

    sibling_prefix = f"{REPO_ROOT.resolve()}-evil"
    with pytest.raises(ValueError, match="outside repository root"):
        resolve_safe_output_dir(sibling_prefix)
