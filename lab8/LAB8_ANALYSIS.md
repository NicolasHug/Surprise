# Lab #8 — AI Output Quality Investigation

**In short:** I tested how well Surprise's SVD recommender predicts the star ratings that real people gave to movies, using the 100,000 ratings of MovieLens 100K. Every rating was predicted by a model that had not seen it during training. SVD was off by about 0.75 stars on average (MAE 0.7469, RMSE 0.9469). I then compared it with NMF on exactly the same data: NMF was worse on both measures (MAE 0.7636, RMSE 0.9722), so I keep SVD. The gap is small, and I have not yet measured how much it moves between different splits, so I treat it as a modest advantage, not a proven one.

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Team / student(s) and GitHub handle(s) | Waleed Younis — [@Wali007-lab](https://github.com/Wali007-lab/Surprise) (individual work) |
| Fork / `semester-investigation` branch | https://github.com/Wali007-lab/Surprise/tree/semester-investigation (work done on branch [`lab8-waleed`](https://github.com/Wali007-lab/Surprise/tree/lab8-waleed)) |
| Evaluated system, source component link | Surprise's rating predictors `SVD` and `NMF`, run on my fork's checkout and scored by the evaluation script `lab8/evaluate_models.py` ([`lab8/evaluate_models.py`](https://github.com/Wali007-lab/Surprise/blob/lab8-waleed/lab8/evaluate_models.py), in folder [`lab8/`](https://github.com/Wali007-lab/Surprise/tree/lab8-waleed/lab8)). Predicting ratings is Surprise's core task. |
| Source revision (commit SHA) | [`1408420770aebc7dab13715ef6a48694ab376cca`](https://github.com/Wali007-lab/Surprise/commit/1408420770aebc7dab13715ef6a48694ab376cca) — "lab8: add evaluation workflow", one commit ahead of `NicolasHug/Surprise:master`. |
| Stakeholder concern | Maya (AI Quality Lead): green tests only show the code runs, not that the predicted ratings are any good. She wants to know how accurate the predictions are compared to what real users rated, and whether another model would do better. |
| GQM goal | **Analyze** the rating-prediction functionality of Surprise in my fork **for the purpose of** evaluating it, **with respect to** prediction accuracy, **from the viewpoint of** Maya, the AI Quality Lead, **in the context of** MovieLens 100K ratings on a GitHub-hosted Ubuntu CPU runner. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How accurate is SVD when it predicts ratings it has not seen? | **RMSE** (main metric, in stars, lower is better): the typical size of the error, with big mistakes counting extra. **MAE** (lower is better): the plain average error in stars, easy to explain to Maya. |
| **Q2** | Is SVD or NMF more accurate on the same data? | The same two metrics for NMF, computed on the same test ratings, so the two models can be compared fairly. |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | MovieLens 100K, GroupLens Research: https://grouplens.org/datasets/movielens/100k/ (Harper & Konstan, "The MovieLens Datasets: History and Context", 2015). |
| Reference outcome / ground truth and its limitations | The real star ratings (1 to 5) that users gave to movies. Limits: they come from one community on one website; users chose which movies to rate, so unrated movies are unknown, not "disliked"; the result may not carry over to other kinds of data. |
| Size evaluated (users/items, ratings, queries or images) | 100,000 ratings (943 users, 1,682 movies). With 3 folds, each rating is tested exactly once: about 33,333 test ratings per fold, trained on about 66,667. |
| Train/validation/test split or held-out selection; leakage safeguards | 3-fold cross-validation with Surprise `cross_validate()`. In each fold the model learns only from the training part and is scored only on the held-out part, so no rating is trained on and tested in the same fold. SVD and NMF use the same folds. |
| Model/weights, software version, metric settings (e.g., K, thresholds, label mapping) | `SVD(random_state=42)` and `NMF(random_state=42)`, default settings, trained from scratch (no pretrained weights). Metrics: RMSE and MAE between predicted and real rating. No K or thresholds are needed. Python 3.12; Surprise installed from the fork checkout with `pip install .`. **How the score works:** for each held-out rating the model predicts a number, the error is the difference from the real rating, and RMSE and MAE are averaged over all test ratings in a fold, then over the 3 folds. |
| Baseline and comparison configuration (or justified alternative analysis) | Baseline: **SVD**. Comparison: **NMF**. Same data, same folds, same seed, same metrics; only the algorithm changes. |

## 3. GitHub execution and measured results

**Evaluation script/source URL:** [`lab8/evaluate_models.py`](https://github.com/Wali007-lab/Surprise/blob/lab8-waleed/lab8/evaluate_models.py) and the workflow [`lab8.yml`](https://github.com/Wali007-lab/Surprise/blob/lab8-waleed/.github/workflows/lab8.yml)  
**GitHub Actions run URL(s):** [Run #1](https://github.com/Wali007-lab/Surprise/actions/runs/47110935473) (successful evaluation run)  
**Runner / runtime / relevant versions:** GitHub-hosted Ubuntu runner (CPU), Python 3.12, Surprise installed from the fork checkout with `pip install .`  
**Result artifact or report URL (if available):** none; the numbers are copied below from the run log

| Evaluation | Cases evaluated | Primary metric (name, value, units) | Complementary metric / observation |
|---|---:|---|---|
| Baseline: SVD | 100,000 ratings, each tested once | RMSE **0.9469** stars | MAE **0.7469** stars |
| Comparison: NMF | 100,000 ratings, each tested once | RMSE **0.9722** stars | MAE **0.7636** stars |

Difference (NMF minus SVD): RMSE +0.0253 (about 2.7% worse than SVD), MAE +0.0167 (about 2.2% worse).

**One meaningful difference or observed failure:** SVD had lower error than NMF on both metrics, so it predicts held-out ratings more accurately. The gap is small: about 0.025 stars of RMSE. In practical terms, both models are typically about three quarters of a star away from the real rating, so neither is precise enough to treat any single predicted rating as exact.

## 4. Interpretation and engineering decision

**Answer to Q1 (supported by your numbers):** SVD reached RMSE 0.9469 and MAE 0.7469, so on average its predictions are about 0.75 stars away from the real rating on a 1 to 5 scale. That is a reasonable result for a default model on this dataset, but a typical prediction can still be about one star off.

**Answer to Q2 (supported by your comparison or alternative evidence):** SVD beat NMF on both metrics (RMSE 0.9469 vs 0.9722, MAE 0.7469 vs 0.7636) under identical folds and seed. Both metrics point the same way, but the margin is small, and whether it would hold on other splits remains unknown.

**What I learned from each result:**

- **SVD alone:** its error is around three quarters of a star, which is useful but not exact. This is the answer to Maya's "how good is it".
- **SVD vs NMF:** both metrics agree that SVD is better, which makes the direction more believable than if only one metric favored it. Because the margin is only about 2 to 3%, I treat it as a modest advantage, not a clear win.
- **Cross-check with Surprise's own benchmark:** the project README reports SVD at RMSE 0.934 / MAE 0.737 and NMF at RMSE 0.963 / MAE 0.758 on MovieLens 100K with 5-fold cross-validation and default settings. My numbers have the same ordering (SVD better) and a similar gap (README: 0.029 RMSE; mine: 0.025). My absolute errors are slightly higher, which is plausible because 3 folds train on about 67% of the ratings instead of 80%. This is the maintainers' own benchmark, not independent ground truth, but it shows my pipeline gives believable results.
- **What I could not learn:** I have no per-fold spread or repeated runs yet, so I cannot say how much the scores move between splits. Both models also use default settings, so NMF might close the gap if tuned.

**Main limitation / validity concern:** One dataset, one seed, 3 folds and default settings. A gap of 0.025 RMSE could shrink or even flip with different splits or tuning, and I did not measure that variation. Also, RMSE and MAE measure rating-prediction error, not the quality of a top-10 recommendation list, so they say nothing about whether users would be shown the right movies.

**Engineering decision and next useful investigation:** Keep SVD as the preferred rating predictor for now, because it was more accurate on both metrics, but do not call the choice final. Next steps: (1) record per-fold results and their standard deviation, or repeat with 5 folds and several seeds, to check that SVD wins consistently; (2) lightly tune both models so the comparison is not just defaults; (3) add a ranking measure such as Precision or Recall@10 to see whether lower rating error gives better recommendations; (4) look at errors per user and per movie to find where predictions fail, for example users with very few ratings.

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | https://github.com/Wali007-lab/Surprise/blob/semester-investigation/LAB8_ANALYSIS.md |
| Pull request URL | (pending — opened after this analysis is committed) |
| Merged-commit URL | (pending — available after the merge) |
| Student 1 — meaningful contribution and commit link(s) | Waleed Younis: created `lab8/evaluate_models.py`, created the `lab8.yml` workflow and configured GitHub Actions, installed the repository from the checkout with `pip install .`, executed the MovieLens 100K evaluation, and collected the RMSE/MAE results for SVD and NMF. Commit: [`1408420`](https://github.com/Wali007-lab/Surprise/commit/1408420770aebc7dab13715ef6a48694ab376cca) |
| Student 2 — meaningful contribution and commit link(s), if applicable | Not applicable (individual work) |
| LLM assistance used (if any), and how its output was checked | Microsoft Copilot was used to help understand the Surprise documentation, evaluation metrics, workflow configuration, and report structure. All code, workflow executions, dataset selection, calculations, and results were independently verified through actual GitHub Actions runs. |
