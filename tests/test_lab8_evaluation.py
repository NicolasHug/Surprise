"""Verification tests for Lab 8 evaluation metrics and fold consistency."""

import json
import math
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import lab8.evaluate_recommenders as evaluate_recommenders
from lab8.evaluate_recommenders import (
    compute_metrics,
    evaluate_models_on_dataset,
    format_markdown_report,
    OUTPUT_DIR,
    REPO_ROOT,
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


def test_fixed_output_dir_and_report_files(monkeypatch, tmp_path):
    """Verify OUTPUT_DIR is fixed under REPO_ROOT and main writes both reports."""
    assert OUTPUT_DIR == REPO_ROOT / "lab8-reports"

    target_dir = tmp_path / "lab8-reports"
    sample_results = {
        "folds": [
            {
                "fold": 1,
                "train_ratings": 80,
                "train_users": 10,
                "train_items": 10,
                "test_ratings": 20,
            }
        ],
        "per_model_folds": {
            "SVD": [
                {
                    "fold": 1,
                    "n_predictions": 20,
                    "rmse": 0.90,
                    "mae": 0.70,
                    "impossible_count": 0,
                    "fit_time_sec": 0.1,
                    "test_time_sec": 0.05,
                }
            ],
            "KNNBasic": [
                {
                    "fold": 1,
                    "n_predictions": 20,
                    "rmse": 0.95,
                    "mae": 0.75,
                    "impossible_count": 1,
                    "fit_time_sec": 0.05,
                    "test_time_sec": 0.1,
                }
            ],
        },
        "summaries": {
            "SVD": {
                "n_folds": 1,
                "total_test_ratings": 20,
                "total_impossible_predictions": 0,
                "rmse_mean": 0.90,
                "rmse_std_ddof0": 0.0,
                "rmse_std_ddof1": 0.0,
                "mae_mean": 0.70,
                "mae_std_ddof0": 0.0,
                "mae_std_ddof1": 0.0,
                "total_fit_time_sec": 0.1,
                "total_test_time_sec": 0.05,
            },
            "KNNBasic": {
                "n_folds": 1,
                "total_test_ratings": 20,
                "total_impossible_predictions": 1,
                "rmse_mean": 0.95,
                "rmse_std_ddof0": 0.0,
                "rmse_std_ddof1": 0.0,
                "mae_mean": 0.75,
                "mae_std_ddof0": 0.0,
                "mae_std_ddof1": 0.0,
                "total_fit_time_sec": 0.05,
                "total_test_time_sec": 0.1,
            },
        },
    }

    monkeypatch.setattr(evaluate_recommenders, "OUTPUT_DIR", target_dir)
    monkeypatch.setattr(
        evaluate_recommenders,
        "verify_fork_installation",
        lambda: {
            "surprise_version": "1.1.5",
            "surprise_file": "surprise/__init__.py",
            "loaded_from_repo_checkout": True,
        },
    )
    monkeypatch.setattr(evaluate_recommenders, "ensure_ml100k_folds", lambda: [])
    monkeypatch.setattr(
        evaluate_recommenders.Dataset,
        "load_from_folds",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        evaluate_recommenders,
        "evaluate_models_on_dataset",
        lambda *_args, **_kwargs: sample_results,
    )

    evaluate_recommenders.main()

    json_path = target_dir / "evaluation_results.json"
    md_path = target_dir / "evaluation_report.md"
    assert json_path.is_file()
    assert md_path.is_file()

    written_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert written_json["dataset"] == "ml-100k"
    assert written_json["results"] == sample_results

    written_md = md_path.read_text(encoding="utf-8")
    assert "SVD" in written_md and "KNNBasic" in written_md
