"""Reproducible Lab 8 evaluation comparing SVD and KNNBasic on MovieLens 100K.

Uses Surprise's PredefinedKFold on the five official MovieLens 100K splits
(u1.base/u1.test through u5.base/u5.test) so both algorithms are trained and
evaluated on identical train/test partitions without data leakage.
"""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import joblib
import numpy as np
import scipy

import surprise
from surprise import accuracy, Dataset, KNNBasic, Reader, SVD
from surprise.builtin_datasets import get_dataset_dir
from surprise.model_selection import PredefinedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent

SVD_CONFIG = {
    "n_factors": 100,
    "n_epochs": 20,
    "biased": True,
    "init_mean": 0,
    "init_std_dev": 0.1,
    "lr_all": 0.005,
    "reg_all": 0.02,
    "random_state": 42,
}

KNN_CONFIG = {
    "k": 40,
    "min_k": 1,
    "sim_options": {"name": "msd", "user_based": True, "min_support": 1},
    "verbose": False,
}


def get_git_commit_sha():
    """Return the checked-out Git commit SHA if available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def verify_fork_installation():
    """Verify Surprise is imported from the checked-out repository."""
    surprise_path = Path(surprise.__file__).resolve()
    try:
        is_from_repo = surprise_path.is_relative_to(REPO_ROOT)
    except ValueError:
        is_from_repo = False
    return {
        "surprise_version": surprise.__version__,
        "surprise_file": str(surprise_path),
        "loaded_from_repo_checkout": is_from_repo,
    }


def ensure_ml100k_folds():
    """Download MovieLens 100K via Surprise if needed and return u1..u5 pairs."""
    Dataset.load_builtin("ml-100k", prompt=False)
    ml100k_dir = Path(get_dataset_dir()) / "ml-100k" / "ml-100k"
    folds_files = []
    for fold_num in range(1, 6):
        train_path = ml100k_dir / f"u{fold_num}.base"
        test_path = ml100k_dir / f"u{fold_num}.test"
        if not train_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(
                f"Expected MovieLens 100K fold files missing: {train_path}, {test_path}"
            )
        folds_files.append((str(train_path), str(test_path)))
    return folds_files


def compute_metrics(predictions, expected_count=None):
    """Compute RMSE, MAE, impossible count, and verify Surprise accuracy output."""
    if expected_count is not None and len(predictions) != expected_count:
        raise ValueError(
            f"Expected {expected_count} predictions, got {len(predictions)}"
        )
    if not predictions:
        raise ValueError("Prediction list is empty.")

    rmse_surprise = float(accuracy.rmse(predictions, verbose=False))
    mae_surprise = float(accuracy.mae(predictions, verbose=False))

    errors = [float(p.r_ui - p.est) for p in predictions]
    n = len(errors)
    rmse_manual = math.sqrt(sum(e * e for e in errors) / n)
    mae_manual = sum(abs(e) for e in errors) / n

    if not math.isclose(rmse_surprise, rmse_manual, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(
            f"RMSE mismatch: surprise={rmse_surprise}, manual={rmse_manual}"
        )
    if not math.isclose(mae_surprise, mae_manual, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError(
            f"MAE mismatch: surprise={mae_surprise}, manual={mae_manual}"
        )

    impossible_count = sum(
        1 for p in predictions if p.details.get("was_impossible", False)
    )
    return {
        "n_predictions": n,
        "rmse": rmse_surprise,
        "mae": mae_surprise,
        "impossible_count": impossible_count,
    }


def evaluate_algorithm_on_fold(algo_factory, trainset, testset):
    """Fit a fresh algorithm instance on trainset and evaluate on testset."""
    algo = algo_factory()
    t0 = time.perf_counter()
    algo.fit(trainset)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    predictions = algo.test(testset)
    test_time = time.perf_counter() - t1

    metrics = compute_metrics(predictions, expected_count=len(testset))
    metrics["fit_time_sec"] = fit_time
    metrics["test_time_sec"] = test_time
    return metrics


def summarize_folds(fold_results):
    """Aggregate per-fold metrics with mean and population/sample std."""
    rmses = [r["rmse"] for r in fold_results]
    maes = [r["mae"] for r in fold_results]
    fit_times = [r["fit_time_sec"] for r in fold_results]
    test_times = [r["test_time_sec"] for r in fold_results]

    return {
        "n_folds": len(fold_results),
        "total_test_ratings": sum(r["n_predictions"] for r in fold_results),
        "total_impossible_predictions": sum(
            r["impossible_count"] for r in fold_results
        ),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std_ddof0": float(np.std(rmses, ddof=0)),
        "rmse_std_ddof1": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
        "mae_mean": float(np.mean(maes)),
        "mae_std_ddof0": float(np.std(maes, ddof=0)),
        "mae_std_ddof1": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
        "total_fit_time_sec": float(sum(fit_times)),
        "total_test_time_sec": float(sum(test_times)),
    }


def evaluate_models_on_dataset(data, cv):
    """Evaluate SVD and KNNBasic on identical folds produced by cv.split(data)."""
    model_factories = {
        "SVD": lambda: SVD(**SVD_CONFIG),
        "KNNBasic": lambda: KNNBasic(**KNN_CONFIG),
    }
    per_model_folds = {name: [] for name in model_factories}
    fold_metadata = []

    for fold_idx, (trainset, testset) in enumerate(cv.split(data), start=1):
        fold_info = {
            "fold": fold_idx,
            "train_ratings": trainset.n_ratings,
            "train_users": trainset.n_users,
            "train_items": trainset.n_items,
            "test_ratings": len(testset),
        }
        fold_metadata.append(fold_info)

        for name, factory in model_factories.items():
            fold_metrics = evaluate_algorithm_on_fold(factory, trainset, testset)
            fold_metrics["fold"] = fold_idx
            per_model_folds[name].append(fold_metrics)

    summaries = {
        name: summarize_folds(results) for name, results in per_model_folds.items()
    }
    return {
        "folds": fold_metadata,
        "per_model_folds": per_model_folds,
        "summaries": summaries,
    }


def format_markdown_report(report):
    """Render a concise Markdown summary of the Lab 8 evaluation results."""
    env = report["environment"]
    svd_sum = report["results"]["summaries"]["SVD"]
    knn_sum = report["results"]["summaries"]["KNNBasic"]
    dataset_name = report.get("dataset", "ml-100k")
    split_desc = report.get(
        "split",
        "PredefinedKFold (u1.base/u1.test through u5.base/u5.test)",
    )
    configs = report.get(
        "configs",
        {"SVD": SVD_CONFIG, "KNNBasic": KNN_CONFIG},
    )

    lines = [
        "# Lab 8 Automated Evaluation Report (MovieLens 100K, u1–u5)",
        "",
        "## Environment and Provenance",
        f"- **Git commit SHA:** `{env['git_commit_sha']}`",
        f"- **Python:** `{env['python_version']}` (`{env['platform']}`)",
        f"- **Surprise:** `{env['surprise_version']}` (`{env['surprise_file']}`)",
        f"- **Loaded from repo checkout:** `{env['loaded_from_repo_checkout']}`",
        (
            f"- **Dependencies:** `numpy=={env['numpy_version']}`, "
            f"`scipy=={env['scipy_version']}`, `joblib=={env['joblib_version']}`"
        ),
        "",
        "## Dataset and Algorithm Settings",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Split:** `{split_desc}`",
        f"- **SVD settings:** `{json.dumps(configs['SVD'], sort_keys=True)}`",
        f"- **KNNBasic settings:** `{json.dumps(configs['KNNBasic'], sort_keys=True)}`",
        "",
        "## Summary Results (5 Predefined Folds: u1–u5)",
        "",
        (
            "| Algorithm | Total Test Ratings | RMSE Mean | RMSE Std (ddof=0) | "
            "MAE Mean | MAE Std (ddof=0) | Impossible Predictions | "
            "Fit Time (s) | Test Time (s) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, s in [("SVD", svd_sum), ("KNNBasic", knn_sum)]:
        lines.append(
            f"| {name} | {s['total_test_ratings']} | {s['rmse_mean']:.4f} | "
            f"{s['rmse_std_ddof0']:.4f} | {s['mae_mean']:.4f} | "
            f"{s['mae_std_ddof0']:.4f} | {s['total_impossible_predictions']} | "
            f"{s['total_fit_time_sec']:.2f} | {s['total_test_time_sec']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Fold Breakdown",
            "",
            (
                "| Fold | Train Ratings | Test Ratings | SVD RMSE | SVD MAE | "
                "SVD Impossible | KNNBasic RMSE | KNNBasic MAE | "
                "KNNBasic Impossible |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    svd_folds = report["results"]["per_model_folds"]["SVD"]
    knn_folds = report["results"]["per_model_folds"]["KNNBasic"]
    for meta, sf, kf in zip(report["results"]["folds"], svd_folds, knn_folds):
        lines.append(
            f"| {meta['fold']} | {meta['train_ratings']} | "
            f"{meta['test_ratings']} | {sf['rmse']:.4f} | {sf['mae']:.4f} | "
            f"{sf['impossible_count']} | {kf['rmse']:.4f} | {kf['mae']:.4f} | "
            f"{kf['impossible_count']} |"
        )

    rmse_diff = knn_sum["rmse_mean"] - svd_sum["rmse_mean"]
    mae_diff = knn_sum["mae_mean"] - svd_sum["mae_mean"]
    lines.extend(
        [
            "",
            "## Comparison (KNNBasic minus SVD)",
            f"- **Mean RMSE difference:** `{rmse_diff:+.4f}`",
            f"- **Mean MAE difference:** `{mae_diff:+.4f}`",
        ]
    )
    return "\n".join(lines) + "\n"


def resolve_safe_output_dir(output_dir):
    """Resolve output_dir and verify it stays inside the repository root."""
    repo_root = os.path.realpath(REPO_ROOT)
    raw_path = Path(output_dir)
    candidate = (
        os.path.realpath(raw_path)
        if raw_path.is_absolute()
        else os.path.realpath(os.path.join(repo_root, raw_path))
    )
    try:
        common = os.path.commonpath([repo_root, candidate])
    except ValueError as exc:
        raise ValueError(
            f"Invalid output directory outside repository root ({repo_root}): "
            f"{output_dir}"
        ) from exc
    if common != repo_root:
        raise ValueError(
            f"Invalid output directory outside repository root ({repo_root}): "
            f"{output_dir}"
        )
    return Path(candidate)


def main():
    """Run MovieLens 100K 5-fold evaluation and export JSON and Markdown reports."""
    parser = argparse.ArgumentParser(
        description="Evaluate SVD vs KNNBasic on MovieLens 100K predefined folds."
    )
    parser.add_argument(
        "--output-dir",
        default="lab8-reports",
        help="Directory for JSON and Markdown evaluation artifacts.",
    )
    args = parser.parse_args()

    fork_info = verify_fork_installation()
    if not fork_info["loaded_from_repo_checkout"]:
        raise RuntimeError(
            "Surprise must be imported from the checked-out repository, "
            f"got: {fork_info['surprise_file']}"
        )
    env_info = {
        **fork_info,
        "git_commit_sha": get_git_commit_sha(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "joblib_version": joblib.__version__,
    }

    folds_files = ensure_ml100k_folds()
    data = Dataset.load_from_folds(folds_files, reader=Reader("ml-100k"))
    pkf = PredefinedKFold()

    results = evaluate_models_on_dataset(data, pkf)
    report = {
        "dataset": "ml-100k",
        "split": "PredefinedKFold (u1.base/u1.test through u5.base/u5.test)",
        "configs": {"SVD": SVD_CONFIG, "KNNBasic": KNN_CONFIG},
        "environment": env_info,
        "results": results,
    }

    out_dir = resolve_safe_output_dir(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evaluation_results.json"
    md_path = out_dir / "evaluation_report.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = format_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")


if __name__ == "__main__":
    main()

