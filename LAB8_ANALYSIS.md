# Lab #8 — AI Output Quality Investigation

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Team / student(s) and GitHub handle(s) | Basam Butt — `@201400160-wq` (individual Lab 8 branch) |
| Fork / `semester-investigation` branch | https://github.com/Wali007-lab/Surprise/tree/semester-investigation (working branch: https://github.com/Wali007-lab/Surprise/tree/lab8-Basam) |
| Evaluated system, source component link | Surprise (`1.1.5`) rating prediction: [`SVD`](https://github.com/Wali007-lab/Surprise/blob/lab8-Basam/surprise/prediction_algorithms/matrix_factorization.pyx) vs. [`KNNBasic`](https://github.com/Wali007-lab/Surprise/blob/lab8-Basam/surprise/prediction_algorithms/knns.py), orchestrated by [`lab8/evaluate_recommenders.py`](https://github.com/Wali007-lab/Surprise/blob/lab8-Basam/lab8/evaluate_recommenders.py) |
| Source revision (commit SHA) | `TODO — record commit SHA after committing and pushing to lab8-Basam` |
| Stakeholder concern | Maya (AI Quality Lead) needs evidence that Surprise's rating predictions are accurate against trustworthy ground-truth user–movie ratings—not merely that the software installs and executes—and wants a controlled comparison against a reasonable alternative predictor before approving the feature. |
| GQM goal | Analyze **Surprise's rating-prediction algorithms (`SVD` and `KNNBasic`)** for the purpose of **evaluating predictive output quality and comparing model accuracy**, with respect to **rating-prediction error (RMSE and MAE) on held-out user–movie ratings**, from the viewpoint of **Maya (AI Quality Lead)**, in the context of **the `Wali007-lab/Surprise` fork evaluated on MovieLens 100K inside a GitHub-hosted Ubuntu CPU runner**. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How accurately does Surprise predict held-out user–movie ratings? | **RMSE** (primary, in rating stars `[1, 5]`; lower is better, penalizing large prediction errors via squared residuals) and **MAE** (secondary, in rating stars; lower is better, measuring average absolute star error). Together they quantify real rating error against actual user ratings. |
| **Q2** | Does `KNNBasic` perform better or worse than `SVD` on the same evaluation cases? | Mean and standard deviation of **RMSE** and **MAE** across all 5 predefined MovieLens 100K folds (`u1`–`u5`), plus **impossible-prediction fallback count** and fit/test runtime, showing both accuracy differences and cold-start behavior on identical train/test splits. |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | **MovieLens 100K** (`ml-100k`) by GroupLens Research: https://grouplens.org/datasets/movielens/100k/ (downloaded during CI via Surprise `Dataset.load_builtin("ml-100k", prompt=False)` from `https://files.grouplens.org/datasets/movielens/ml-100k.zip`). |
| Reference outcome / ground truth and its limitations | Explicit integer movie ratings (`1` to `5` stars) submitted by real users (`user_id`, `item_id`, `rating`, `timestamp`). Limitations: historical ratings (1997–1998), sparse observation matrix, and missing ratings are not missing at random (selection bias toward watched/rated movies). |
| Size evaluated (users/items, ratings, queries or images) | 100,000 total ratings in MovieLens 100K (943 users, 1,682 movies); 5 predefined folds each having 80,000 training ratings (`u*.base`) and 20,000 held-out test ratings (`u*.test`), yielding **100,000 total evaluated test predictions** per algorithm across `u1`–`u5` (`TODO — confirm exact measured counts from CI output`). |
| Train/validation/test split or held-out selection; leakage safeguards | Official predefined 5-fold splits `u1.base`/`u1.test` through `u5.base`/`u5.test` loaded via `Dataset.load_from_folds(...)` and iterated once per fold with `PredefinedKFold().split(data)`. Each fold's `trainset` and `testset` objects are passed unchanged to a fresh `SVD` instance and a fresh `KNNBasic` instance, preventing train/test overlap and cross-fold state leakage. |
| Model/weights, software version, metric settings (e.g., K, thresholds, label mapping) | Fork `scikit-surprise==1.1.5` built from source checkout (`pip install -e .`). **RMSE**: $\sqrt{\frac{1}{N}\sum_{i=1}^{N}(r_i - \hat{r}_i)^2}$ and **MAE**: $\frac{1}{N}\sum_{i=1}^{N}|r_i - \hat{r}_i|$, where denominator $N = 20{,}000$ per fold (aggregated as mean and `ddof=0` std across $5$ folds, matching Surprise's `cross_validate`, and verified independently against `surprise.accuracy`). |
| Baseline and comparison configuration (or justified alternative analysis) | **Baseline (`SVD`):** `n_factors=100, n_epochs=20, biased=True, init_mean=0, init_std_dev=0.1, lr_all=0.005, reg_all=0.02, random_state=42`. **Comparison (`KNNBasic`):** `k=40, min_k=1, sim_options={"name": "msd", "user_based": True, "min_support": 1}, verbose=False`. |

**Primary validity risk:** Evaluating rating prediction accuracy (RMSE/MAE) on already-observed MovieLens 100K pairs measures pointwise star-rating error, not top-K ranking quality, diversity, or performance on unseen/cold-start interactions in a live recommender UI.

## 3. GitHub execution and measured results

**Evaluation script/source URL:** https://github.com/Wali007-lab/Surprise/blob/lab8-Basam/lab8/evaluate_recommenders.py (workflow: https://github.com/Wali007-lab/Surprise/blob/lab8-Basam/.github/workflows/lab8.yml)  
**GitHub Actions run URL(s):** `TODO — record GitHub Actions run URL after pushing lab8-Basam`  
**Runner / runtime / relevant versions:** `ubuntu-24.04`, Python `3.12` (`TODO — record exact CPython, scikit-surprise, numpy, scipy, joblib versions from Actions log`)  
**Result artifact or report URL (if available):** `TODO — record lab8-evaluation-report artifact URL / link from Actions run`

| Evaluation | Cases evaluated | Primary metric (name, value, units) | Complementary metric / observation |
|---|---:|---|---|
| Baseline (`SVD`, `random_state=42`) | `TODO` (expected `100,000` across 5 folds) | `TODO` (Mean RMSE ± Std, stars) | `TODO` (Mean MAE ± Std, impossible count, fit/test time) |
| Comparison (`KNNBasic`, `k=40`, `msd`, user-based) | `TODO` (expected `100,000` across 5 folds) | `TODO` (Mean RMSE ± Std, stars) | `TODO` (Mean MAE ± Std, impossible count, fit/test time) |

**One meaningful difference or observed failure:** `TODO — summarize the measured RMSE/MAE difference between SVD and KNNBasic, impossible-prediction differences, and any local Windows vs. Ubuntu CI execution issues observed.`

## 4. Interpretation and engineering decision

**Answer to Q1 (supported by your numbers):** `TODO — answer Q1 using the measured SVD and KNNBasic RMSE/MAE values and evaluated count from the GitHub Actions run.`

**Answer to Q2 (supported by your comparison or alternative evidence):** `TODO — answer Q2 comparing KNNBasic vs. SVD across the identical 5 folds.`

**Main limitation / validity concern:** Offline RMSE/MAE evaluation on MovieLens 100K (1997–1998 explicit star ratings) reflects pointwise error on user-selected ratings and does not measure top-N recommendation relevance, cold-start user experience, or production latency on modern/larger datasets.

**Engineering decision and next useful investigation:** `TODO — state justified decision based on the measured CI results (e.g., retain SVD over KNNBasic for rating prediction, and follow up with hyperparameter tuning or top-K ranking metrics such as Precision@K/NDCG@K).`

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | `TODO — add link on semester-investigation after merge` |
| Pull request URL | `TODO — open PR from lab8-Basam targeting semester-investigation within Wali007-lab/Surprise` |
| Merged-commit URL | `TODO — add merge commit URL after merging PR (use merge commit, not squash)` |
| Student 1 — meaningful contribution and commit link(s) | Basam Butt (`@201400160-wq`): `TODO — add commit link(s) for evaluation script, workflow, tests, and analysis` |
| Student 2 — meaningful contribution and commit link(s), if applicable | N/A (individual Lab 8 investigation on `lab8-Basam`) |
| LLM assistance used (if any), and how its output was checked | An LLM assisted with inspecting Surprise's `PredefinedKFold`/`accuracy` APIs, writing `lab8/evaluate_recommenders.py`, `tests/test_lab8_evaluation.py`, `.github/workflows/lab8.yml`, and drafting `LAB8_ANALYSIS.md`. All API signatures were verified against the checked-out Surprise source (`dataset.py`, `split.py`, `accuracy.py`, `matrix_factorization.pyx`, `knns.py`), Python/YAML syntax and `git diff` were checked locally, and `TODO — verify measured metrics and CI run logs after GitHub Actions execution`. |

