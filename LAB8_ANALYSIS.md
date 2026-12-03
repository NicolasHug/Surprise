# Lab #8 — AI Output Quality Investigation

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Team / student(s) and GitHub handle(s) | Basam Butt — `@201400160-wq` (individual Lab 8 branch) |
| Fork / `semester-investigation` branch | https://github.com/Wali007-lab/Surprise/tree/semester-investigation (working branch: https://github.com/Wali007-lab/Surprise/tree/lab8-Basam) |
| Evaluated system, source component link | Surprise (`1.1.5`) rating prediction: [`SVD`](https://github.com/Wali007-lab/Surprise/blob/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a/surprise/prediction_algorithms/matrix_factorization.pyx) vs. [`KNNBasic`](https://github.com/Wali007-lab/Surprise/blob/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a/surprise/prediction_algorithms/knns.py), orchestrated by [`lab8/evaluate_recommenders.py`](https://github.com/Wali007-lab/Surprise/blob/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a/lab8/evaluate_recommenders.py) |
| Source revision (commit SHA) | `6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a` (https://github.com/Wali007-lab/Surprise/commit/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a) |
| Stakeholder concern | Maya (AI Quality Lead) needs evidence that Surprise's rating predictions are accurate against trustworthy ground-truth user–movie ratings—not merely that the software installs and executes—and wants a controlled comparison against a reasonable alternative predictor before approving the feature. |
| GQM goal | Analyze **Surprise's rating-prediction algorithms (`SVD` and `KNNBasic`)** for the purpose of **evaluating predictive output quality and comparing model accuracy**, with respect to **rating-prediction error (RMSE and MAE) on held-out user–movie ratings**, from the viewpoint of **Maya (AI Quality Lead)**, in the context of **the `Wali007-lab/Surprise` fork evaluated on MovieLens 100K inside a GitHub-hosted Ubuntu CPU runner**. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How accurately does Surprise predict held-out user–movie ratings? | **RMSE** (primary, in rating stars `[1, 5]`; lower is better, penalizing large prediction errors via squared residuals) and **MAE** (secondary, in rating stars; lower is better, measuring average absolute star error). Together they quantify real rating error against actual user ratings. |
| **Q2** | Does `KNNBasic` perform better or worse than `SVD` on the same evaluation cases? | Mean and standard deviation of **RMSE** and **MAE** across all 5 predefined MovieLens 100K folds (`u1`–`u5`), plus `PredictionImpossible` fallback count and fit/test runtime, showing both accuracy differences and fallback behavior on identical train/test splits. |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | **MovieLens 100K** (`ml-100k`) by GroupLens Research: https://grouplens.org/datasets/movielens/100k/ (downloaded during CI via Surprise `Dataset.load_builtin("ml-100k", prompt=False)` from `https://files.grouplens.org/datasets/movielens/ml-100k.zip`). |
| Reference outcome / ground truth and its limitations | Explicit integer movie ratings (`1` to `5` stars) submitted by real users (`user_id`, `item_id`, `rating`, `timestamp`). Limitations: historical ratings (1997–1998), sparse observation matrix, and missing ratings are not missing at random (selection bias toward watched/rated movies). |
| Size evaluated (users/items, ratings, queries or images) | 100,000 total ratings in MovieLens 100K (943 users, 1,682 movies); verified in CI across 5 predefined folds with **80,000 training ratings** (`u*.base`) and **20,000 held-out test ratings** (`u*.test`) per fold, yielding **100,000 total evaluated test predictions** per algorithm across `u1`–`u5`. |
| Train/validation/test split or held-out selection; leakage safeguards | Official predefined 5-fold splits `u1.base`/`u1.test` through `u5.base`/`u5.test` loaded via `Dataset.load_from_folds(...)` and iterated once per fold with `PredefinedKFold().split(data)`. Each fold's `trainset` and `testset` objects are passed unchanged to a fresh `SVD` instance and a fresh `KNNBasic` instance, preventing train/test overlap and cross-fold state leakage. |
| Model/weights, software version, metric settings (e.g., K, thresholds, label mapping) | Fork `scikit-surprise==1.1.5` built from source checkout (`pip install -e .`). **RMSE**: $\sqrt{\frac{1}{N}\sum_{i=1}^{N}(r_i - \hat{r}_i)^2}$ and **MAE**: $\frac{1}{N}\sum_{i=1}^{N}|r_i - \hat{r}_i|$, where denominator $N = 20{,}000$ per fold; `summarize_folds()` computes the unweighted mean and population standard deviation (`ddof=0`) across the 5 fold scores for the Markdown table (also saving sample `ddof=1` std in `evaluation_results.json`), and verifies per-fold values against `surprise.accuracy` within `1e-12`. |
| Baseline and comparison configuration (or justified alternative analysis) | **Baseline (`SVD`):** `n_factors=100, n_epochs=20, biased=True, init_mean=0, init_std_dev=0.1, lr_all=0.005, reg_all=0.02, random_state=42`. **Comparison (`KNNBasic`):** `k=40, min_k=1, sim_options={"name": "msd", "user_based": True, "min_support": 1}, verbose=False`. |

**Primary validity risk:** Evaluating rating prediction accuracy (RMSE/MAE) on already-observed MovieLens 100K pairs measures pointwise star-rating error, not top-K ranking quality, diversity, or performance on unseen/cold-start interactions in a live recommender UI.

## 3. GitHub execution and measured results

**Evaluation script/source URL:** https://github.com/Wali007-lab/Surprise/blob/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a/lab8/evaluate_recommenders.py (workflow: https://github.com/Wali007-lab/Surprise/blob/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a/.github/workflows/lab8.yml)  
**GitHub Actions run URL(s):** https://github.com/Wali007-lab/Surprise/actions/runs/47117743667 (`completed` / `success`, `2026-12-03T13:38:05Z`–`13:39:15Z`)  
**Runner / runtime / relevant versions:** `ubuntu-24.04` (`Ubuntu 24.04.5 LTS`, `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`), `CPython 3.12.16`, `scikit-surprise==1.1.5` (`/home/runner/work/Surprise/Surprise/surprise/__init__.py`, `loaded_from_repo_checkout: True`), `numpy==2.5.5`, `scipy==1.18.1`, `joblib==1.6.0`, `pytest==9.2.0` (`3 passed in 0.15s` in `tests/test_lab8_evaluation.py`)  
**Result artifact or report URL (if available):** https://github.com/Wali007-lab/Surprise/actions/runs/47117743667/artifacts/15726249376 (`lab8-evaluation-report`, `2,681` bytes, containing `evaluation_results.json` and `evaluation_report.md`)

| Evaluation | Cases evaluated | Primary metric (name, value, units) | Complementary metric / observation |
|---|---:|---|---|
| Baseline (`SVD`, `random_state=42`) | 100,000 (20,000 × 5 folds) | **RMSE:** `0.9378 ± 0.0095` stars (`ddof=0`) | **MAE:** `0.7395 ± 0.0069` stars (`ddof=0`); `0` impossible predictions; Fit `1.67s`, Test `0.34s` |
| Comparison (`KNNBasic`, `k=40`, `msd`, user-based) | 100,000 (20,000 × 5 folds) | **RMSE:** `0.9801 ± 0.0064` stars (`ddof=0`) | **MAE:** `0.7744 ± 0.0054` stars (`ddof=0`); `167` impossible predictions; Fit `0.61s`, Test `6.54s` |

**Per-fold breakdown (`u1`–`u5`, each with 80,000 train / 20,000 test ratings):**

| Fold | SVD RMSE | SVD MAE | SVD Impossible | KNNBasic RMSE | KNNBasic MAE | KNNBasic Impossible |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.9561 | 0.7524 | 0 | 0.9889 | 0.7834 | 32 |
| 2 | 0.9378 | 0.7366 | 0 | 0.9849 | 0.7751 | 36 |
| 3 | 0.9322 | 0.7340 | 0 | 0.9772 | 0.7710 | 36 |
| 4 | 0.9301 | 0.7340 | 0 | 0.9704 | 0.7671 | 27 |
| 5 | 0.9327 | 0.7405 | 0 | 0.9792 | 0.7755 | 36 |

**One meaningful difference or observed failure:** `KNNBasic` incurred **+0.0423 higher mean RMSE** (`0.9801` vs. `0.9378`) and **+0.0349 higher mean MAE** (`0.7744` vs. `0.7395`) than `SVD`, performing worse on every fold. Operationally, `KNNBasic` raised `PredictionImpossible` **167 times** across the 5 folds (`32, 36, 36, 27, 36`), each handled through `AlgoBase.default_prediction()` falling back to the training set's `global_mean` (per `knns.py`, this occurs when a user/item is unknown or positive-similarity neighbors are fewer than `min_k`; the evaluation recorded total `was_impossible` counts without logging individual reason breakdown). `KNNBasic` also took `6.54s` to score vs. `0.34s` for `SVD` (~19× slower prediction). Locally on Windows (`Python 3.12.10`), building Cython extensions failed due to missing MSVC Build Tools (`Microsoft Visual C++ 14.0 or greater`), so compilation and execution were verified on the GitHub-hosted `ubuntu-24.04` runner.

## 4. Interpretation and engineering decision

**Answer to Q1 (supported by your numbers):** Across all `100,000` held-out MovieLens 100K ratings (`u1`–`u5`), `SVD` (`random_state=42`) achieves a mean RMSE of **`0.9378`** (`std = 0.0095`) and mean MAE of **`0.7395`** (`std = 0.0069`) on the 1–5 star scale with `0` impossible predictions, while `KNNBasic` achieves a mean RMSE of **`0.9801`** (`std = 0.0064`) and mean MAE of **`0.7744`** (`std = 0.0054`) with `167` impossible predictions. Thus Surprise predicts held-out explicit ratings within roughly three-quarters of a star on average (`MAE ~ 0.74` for `SVD`).

**Answer to Q2 (supported by your comparison or alternative evidence):** On identical predefined folds, `KNNBasic` performs **consistently worse** than `SVD` across all five folds (`+0.0423` mean RMSE and `+0.0349` mean MAE), triggers `167` `PredictionImpossible` cases handled through the global-mean fallback compared to `0` for `SVD`, and requires `6.54s` total test time vs. `0.34s` for `SVD` (though `KNNBasic` fits faster: `0.61s` vs. `1.67s`).

**Main limitation / validity concern:** Offline RMSE/MAE evaluation on MovieLens 100K (1997–1998 explicit star ratings) reflects pointwise error on user-selected ratings and does not measure top-N recommendation relevance (`Precision@K`/`NDCG@K`), novelty/diversity, cold-start user experience, or production latency on larger modern datasets.

**Engineering decision and next useful investigation:** **Retain `SVD` over `KNNBasic`** as the primary rating-prediction baseline for MovieLens-scale explicit ratings, because it delivers lower RMSE and MAE on all 5 folds, avoids `PredictionImpossible` global-mean fallbacks (`0` vs. `167` for `KNNBasic`), and scores ~19× faster at prediction time. As the next investigation, evaluate top-N ranking metrics (`Precision@10` / `Recall@10` / `NDCG@10`) and tune `SVD` regularization/learning rate (or compare against `SVDpp` / `KNNBaseline`) on held-out interaction splits.

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | `TODO — add link on semester-investigation after merge` |
| Pull request URL | `TODO — open PR from lab8-Basam targeting semester-investigation within Wali007-lab/Surprise` |
| Merged-commit URL | `TODO — add merge commit URL after merging PR (use merge commit, not squash)` |
| Student 1 — meaningful contribution and commit link(s) | Basam Butt (`@201400160-wq`): evaluation script, unit tests, and GitHub Actions workflow in https://github.com/Wali007-lab/Surprise/commit/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a (`TODO — add final LAB8_ANALYSIS.md commit link after committing`) |
| Student 2 — meaningful contribution and commit link(s), if applicable | N/A (individual Lab 8 investigation on `lab8-Basam`) |
| LLM assistance used (if any), and how its output was checked | An LLM assisted with inspecting Surprise's `PredefinedKFold`/`accuracy` APIs, writing `lab8/evaluate_recommenders.py`, `tests/test_lab8_evaluation.py`, `.github/workflows/lab8.yml`, and updating `LAB8_ANALYSIS.md`. All API signatures were verified against the checked-out Surprise source (`dataset.py`, `split.py`, `accuracy.py`, `matrix_factorization.pyx`, `knns.py`), unit tests (`3 passed`) and full 5-fold MovieLens 100K metrics were executed and verified in GitHub Actions Run `47117743667`, and `accuracy.rmse`/`accuracy.mae` values were cross-checked against direct manual formulas within `1e-12`. |
