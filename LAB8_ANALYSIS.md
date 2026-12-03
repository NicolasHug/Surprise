# Lab #8 — AI Output Quality Investigation

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Team / student(s) and GitHub handle(s) | Basam Butt — `@201400160-wq` |
| Fork / `semester-investigation` branch | https://github.com/Wali007-lab/Surprise/tree/semester-investigation (PR #1 source branch: `lab8-Basam`) |
| Evaluated system, source component link | Surprise (`1.1.5`) rating prediction: [`SVD`](https://github.com/Wali007-lab/Surprise/blob/3a7852957a55c1c42ec550791644f68db926d078/surprise/prediction_algorithms/matrix_factorization.pyx) vs. [`KNNBasic`](https://github.com/Wali007-lab/Surprise/blob/3a7852957a55c1c42ec550791644f68db926d078/surprise/prediction_algorithms/knns.py), evaluated by [`lab8/evaluate_recommenders.py`](https://github.com/Wali007-lab/Surprise/blob/3a7852957a55c1c42ec550791644f68db926d078/lab8/evaluate_recommenders.py) |
| Source revision (commit SHA) | Merged commit [`3a7852957a55c1c42ec550791644f68db926d078`](https://github.com/Wali007-lab/Surprise/commit/3a7852957a55c1c42ec550791644f68db926d078) on `semester-investigation` (CI evaluated PR #1 head commit [`203144fe552535aefd60041f0384178eb167dbd5`](https://github.com/Wali007-lab/Surprise/commit/203144fe552535aefd60041f0384178eb167dbd5), merged without modification) |
| Stakeholder concern | Maya (AI Quality Lead) needs empirical evidence of how accurately Surprise predicts held-out user–movie ratings against trustworthy ground truth—beyond installation or smoke checks—and needs a controlled comparison between `SVD` and `KNNBasic` on identical splits before relying on a predictor. |
| GQM goal | Analyze Surprise's rating-prediction algorithms (`SVD` and `KNNBasic`) for the purpose of evaluating predictive output quality and comparing candidate models, with respect to held-out rating-prediction error (RMSE and MAE) and fallback reliability, from the viewpoint of Maya (AI Quality Lead), in the context of the `Wali007-lab/Surprise` fork evaluated on the five predefined MovieLens 100K folds (`u1`–`u5`) inside a GitHub-hosted `ubuntu-24.04` CPU runner. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How accurately does Surprise predict held-out user–movie ratings? | **RMSE** (primary, in stars on the 1–5 rating scale; square root of mean squared error, so it weights larger rating errors more heavily and is standard for rating prediction) and **MAE** (complementary, in stars; mean absolute error, giving the direct average deviation in stars without squaring outliers). Both directly measure error against real user ratings. |
| **Q2** | Does `KNNBasic` perform better or worse than `SVD` on the same evaluation cases? | Five-fold mean and population standard deviation (`ddof=0`) of **RMSE** and **MAE** across identical `u1`–`u5` folds, alongside per-fold comparisons, `PredictionImpossible` global-mean fallback counts, and fit/test runtime, enabling a fair paired comparison of accuracy, coverage fallbacks, and prediction speed. |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | **MovieLens 100K** (`ml-100k`) from GroupLens Research: https://grouplens.org/datasets/movielens/100k/ (downloaded during CI by Surprise `Dataset.load_builtin("ml-100k", prompt=False)` from `https://files.grouplens.org/datasets/movielens/ml-100k.zip`). |
| Reference outcome / ground truth and its limitations | Explicit integer user ratings from `1` to `5` stars (`user_id`, `item_id`, `rating`, `timestamp`). Limitations: ratings are historical (1997–1998), the 943 × 1,682 matrix is ~93.7% sparse, missing ratings are Missing Not At Random (user self-selection toward movies they chose to watch/rate), and star-rating error does not directly capture top-N ranking or cold-start quality. |
| Size evaluated (users/items, ratings, queries or images) | Full MovieLens 100K dataset (`943` users, `1,682` movies, `100,000` ratings): each of the 5 predefined folds (`u1`–`u5`) uses `80,000` training ratings and `20,000` held-out test ratings, giving **`100,000` evaluated rating predictions** per algorithm. |
| Train/validation/test split or held-out selection; leakage safeguards | Official predefined 5-fold splits `u1.base`/`u1.test` through `u5.base`/`u5.test`, loaded via `Dataset.load_from_folds(..., reader=Reader("ml-100k"))` and iterated with `PredefinedKFold().split(data)`. Each fold passes identical `trainset` and disjoint `testset` objects to fresh `SVD` and `KNNBasic` instances, preventing train/test overlap and cross-fold state carryover. |
| Model/weights, software version, metric settings (e.g., K, thresholds, label mapping) | Fork `scikit-surprise==1.1.5` installed from source (`python -m pip install --no-deps --no-build-isolation -e .`). Primary metric: $\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(r_i - \hat{r}_i)^2}$; complementary metric: $\mathrm{MAE} = \frac{1}{N}\sum_{i=1}^{N}|r_i - \hat{r}_i|$ ($N = 20{,}000$ per fold). Values are verified against `surprise.accuracy` within `1e-12`, summarized across the 5 folds by unweighted mean and population SD (`ddof=0`; sample `ddof=1` SD is also saved in JSON), and accompanied by `was_impossible` counts. |
| Baseline and comparison configuration (or justified alternative analysis) | **Baseline (`SVD`):** `n_factors=100, n_epochs=20, biased=True, init_mean=0, init_std_dev=0.1, lr_all=0.005, reg_all=0.02, random_state=42`. **Comparison (`KNNBasic`):** `k=40, min_k=1, sim_options={"name": "msd", "user_based": True, "min_support": 1}, verbose=False`. |

## 3. GitHub execution and measured results

**Evaluation script/source URL:** https://github.com/Wali007-lab/Surprise/blob/3a7852957a55c1c42ec550791644f68db926d078/lab8/evaluate_recommenders.py (workflow: https://github.com/Wali007-lab/Surprise/blob/3a7852957a55c1c42ec550791644f68db926d078/.github/workflows/lab8.yml)

**GitHub Actions run URL(s):** https://github.com/Wali007-lab/Surprise/actions/runs/47123560968 (`completed` / `success`, `2026-12-03T14:09:56Z`–`14:11:16Z`; PR #1 SonarCloud checks passed with Quality Gate `OK` and `0` new issues: https://sonarcloud.io/dashboard?id=Wali007-lab_Surprise&pullRequest=1)

**Runner / runtime / relevant versions:** `ubuntu-24.04` (`Ubuntu 24.04.5 LTS`, Hosted Compute Agent), `Python 3.12.16`, `scikit-surprise==1.1.5` (`/home/runner/work/Surprise/Surprise/surprise/__init__.py`, `loaded_from_repo_checkout: True`), `numpy==2.5.5`, `scipy==1.18.1`, `joblib==1.6.0`, `pytest==9.2.0` (`4 passed in 0.18s` in `tests/test_lab8_evaluation.py`)

**Result artifact or report URL (if available):** https://github.com/Wali007-lab/Surprise/actions/runs/47123560968/artifacts/15732070074 (`lab8-evaluation-report`, `2,668` bytes, SHA256 `a9284775ee4fac2c50517badd34c7d9bfd59f77a131fd1195b95941f17ad256b`, containing `evaluation_results.json` and `evaluation_report.md`)

| Evaluation | Cases evaluated | Primary metric (name, value, units) | Complementary metric / observation |
|---|---:|---|---|
| Baseline | 100,000 (20,000 × 5 folds) | `SVD` (`random_state=42`) **RMSE:** `0.9378 ± 0.0095` stars (`ddof=0`) | **MAE:** `0.7395 ± 0.0069` stars (`ddof=0`); `0` impossible predictions; Fit `2.02s`, Test `0.42s` |
| Comparison or alternative analysis | 100,000 (20,000 × 5 folds) | `KNNBasic` (`k=40`, `msd`, user-based) **RMSE:** `0.9801 ± 0.0064` stars (`ddof=0`) | **MAE:** `0.7744 ± 0.0054` stars (`ddof=0`); `167` impossible predictions; Fit `0.69s`, Test `8.13s` |

**One meaningful difference or observed failure:** `KNNBasic` performed worse than `SVD` on both metrics in every single fold (`u1`–`u5`), averaging **+0.0423 higher RMSE** (`0.9801` vs. `0.9378`) and **+0.0349 higher MAE** (`0.7744` vs. `0.7395`)—per-fold RMSE/MAE (`SVD` vs. `KNNBasic`): `u1` `0.9561`/`0.7524` vs. `0.9889`/`0.7834`, `u2` `0.9378`/`0.7366` vs. `0.9849`/`0.7751`, `u3` `0.9322`/`0.7340` vs. `0.9772`/`0.7710`, `u4` `0.9301`/`0.7340` vs. `0.9704`/`0.7671`, `u5` `0.9327`/`0.7405` vs. `0.9792`/`0.7755`. Additionally, `KNNBasic` raised `PredictionImpossible` **167 times** across `u1`–`u5` (`32, 36, 36, 27, 36`) and took `8.13s` to predict vs. `0.42s` for `SVD` (~19× slower). Each `PredictionImpossible` case used Surprise's global-mean fallback (`AlgoBase.default_prediction()` returning `trainset.global_mean`); because `knns.py` raises `PredictionImpossible` for both unseen users/items and insufficient positive-similarity neighbors (`< min_k`) and our evaluation logged only aggregate `was_impossible` counts, these 167 cases cannot all be attributed to cold-start users/items.

## 4. Interpretation and engineering decision

**Answer to Q1 (supported by your numbers):** On `100,000` held-out MovieLens 100K ratings (`u1`–`u5`), `SVD` (`random_state=42`) achieves a 5-fold mean **RMSE of `0.9378 ± 0.0095`** stars and mean **MAE of `0.7395 ± 0.0069`** stars with `0` impossible predictions, while `KNNBasic` achieves **RMSE `0.9801 ± 0.0064`** and **MAE `0.7744 ± 0.0054`** with `167` impossible predictions. Thus `SVD` predicts explicit held-out ratings within roughly three-quarters of a star on average (`MAE ~ 0.74`).

**Answer to Q2 (supported by your comparison or alternative evidence):** `KNNBasic` performs **consistently worse** than `SVD` across all five identical folds (`+0.0423` mean RMSE and `+0.0349` mean MAE), triggers `167` `PredictionImpossible` global-mean fallback predictions compared to `0` for `SVD`, and spends `8.13s` total scoring time vs. `0.42s` for `SVD` (while fitting slightly faster: `0.69s` vs. `2.02s`).

**Main limitation / validity concern:** Pointwise RMSE/MAE on offline MovieLens 100K ratings (1997–1998 explicit 1–5 star ratings) only measures prediction accuracy on user-selected watched items; it does not evaluate top-N ranking metrics (`Precision@K`/`NDCG@K`), novelty or diversity, cold-start onboarding, or latency on larger production catalogs. Also, `tests/test_lab8_evaluation.py` cannot run locally on this Windows environment without `numpy` and Cython build tools, so full execution and tests were verified on the GitHub-hosted `ubuntu-24.04` runner.

**Engineering decision and next useful investigation:** **Adopt `SVD` (`random_state=42`) over `KNNBasic`** as the primary Surprise rating-prediction baseline for MovieLens-scale explicit ratings, because it outperforms `KNNBasic` on both RMSE and MAE in all 5 folds, avoids `PredictionImpossible` global-mean fallbacks (`0` vs. `167`), and scores ~19× faster while passing all CI unit checks and SonarCloud Quality Gate with 0 new issues. Next, evaluate top-N ranking quality (`Precision@10`, `Recall@10`, `NDCG@10`) and compare `SVD` against tuned `SVDpp` and `KNNBaseline` on interaction-based splits.

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | https://github.com/Wali007-lab/Surprise/blob/semester-investigation/LAB8_ANALYSIS.md |
| Pull request URL | https://github.com/Wali007-lab/Surprise/pull/1 (`MERGED` from `lab8-Basam` into `semester-investigation`) |
| Merged-commit URL | https://github.com/Wali007-lab/Surprise/commit/3a7852957a55c1c42ec550791644f68db926d078 |
| Student 1 — meaningful contribution and commit link(s) | Basam Butt (`@201400160-wq`): implemented 5-fold MovieLens 100K `SVD` vs. `KNNBasic` evaluation script, unit tests, and GitHub Actions CI workflow (https://github.com/Wali007-lab/Surprise/commit/6699ba8bd9f77e2c18d733b07d1623f9d5ccfa3a), documented initial verified CI metrics (https://github.com/Wali007-lab/Surprise/commit/d40bd858be960ff55ec9d96c583706194cebadcd), pinned CI binary dependencies and eliminated the CLI output-path vulnerability to pass SonarCloud Quality Gate with 0 new issues (https://github.com/Wali007-lab/Surprise/commit/c2178fd06c74ba7e3a15d72dc027323ce6a9eb81, https://github.com/Wali007-lab/Surprise/commit/203144fe552535aefd60041f0384178eb167dbd5), and merged PR #1 into `semester-investigation` (https://github.com/Wali007-lab/Surprise/commit/3a7852957a55c1c42ec550791644f68db926d078). |
| Student 2 — meaningful contribution and commit link(s), if applicable | Not applicable — individual Lab 8 investigation by Basam Butt (`@201400160-wq`); no second student contributed commits to Lab 8 on `lab8-Basam` or PR #1. |
| LLM assistance used (if any), and how its output was checked | An LLM assisted with inspecting Surprise source modules, drafting `lab8/evaluate_recommenders.py`, `tests/test_lab8_evaluation.py`, and `.github/workflows/lab8.yml`, remediating SonarCloud findings, and formatting `LAB8_ANALYSIS.md`. All API behavior was checked against `surprise/dataset.py`, `split.py`, `accuracy.py`, `matrix_factorization.pyx`, and `knns.py`; syntax and diffs were checked locally (`python -m py_compile`, `git diff --check`); and all metrics, fallback counts, unit tests (`4 passed in 0.18s`), report artifacts (`15732070074`), and SonarCloud Quality Gate (`OK`, `0` new issues) were verified from GitHub Actions Run `47123560968` and SonarCloud PR #1 API output. |
