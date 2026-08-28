# Flight Delay Predictions

A machine learning project that predicts whether a commercial flight will be delayed (arrival delay > 15 minutes) using a year of Illinois flight data from the Bureau of Transportation Statistics. Three classifiers — Logistic Regression (with L1/LASSO regularization), Decision Tree, and Random Forest — are implemented and compared. This was a course project (CS 412) by **Rayyan Athar** and **Om Gor**.

## Repository contents

```
Flight-Delay-Predictions/
├── T_ONTIME_REPORTING.csv                                  # Raw flight data (January 2024, Illinois)
├── LogisticRegLassoDataTransform.ipynb                      # Data pipeline + Logistic Regression (from scratch)
├── DecisionTreeAndRandomForestClassifier_with_visuals.ipynb # Decision Tree & Random Forest (scikit-learn)
├── 412_Report.pdf                                            # Written report: methodology, results, discussion
└── VideoLink.txt                                             # Link to project presentation video
```

> Note: only one month's CSV (`T_ONTIME_REPORTING.csv`) is committed to the repo, but both notebooks load twelve monthly files (`T_ONTIME_REPORTING.csv` through `T_ONTIME_REPORTING 12.csv`) covering all of 2024 — the other eleven aren't in version control, so the notebooks won't run end-to-end as-is without adding them back.

## Dataset

Sourced from [BTS.gov's on-time performance data](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr=b0-gvzr), filtered to Illinois flights. Each row is one flight, with columns including:

`YEAR, QUARTER, MONTH, DAY_OF_MONTH, DAY_OF_WEEK, FL_DATE, OP_UNIQUE_CARRIER, TAIL_NUM, OP_CARRIER_FL_NUM, ORIGIN, ORIGIN_STATE_NM, DEST, DEST_STATE_NM, CRS_DEP_TIME, DEP_TIME, DEP_DELAY, DEP_DEL15, CRS_ARR_TIME, ARR_TIME, ARR_DELAY, ARR_DEL15, CRS_ELAPSED_TIME, ACTUAL_ELAPSED_TIME, DISTANCE, DISTANCE_GROUP`

Combined across all twelve months, the full dataset totaled over 750,000 rows, of which ~74% were not delayed — a moderate class imbalance that both notebooks address with `RandomUnderSampler` on the training split only.

**Target variable:** `IS_DELAY = 1` if `ARR_DELAY > 15` minutes (the FAA's standard delay threshold), else `0`.

## Data preprocessing (shared by both notebooks)

1. Concatenate the twelve monthly CSVs into one DataFrame.
2. Drop columns that leak the outcome or carry no signal: `FL_DATE`, `DEP_TIME`, `DEP_DELAY`, `ARR_TIME`, `ARR_DELAY`, `ACTUAL_ELAPSED_TIME`, `DISTANCE_GROUP`, `YEAR`, `OP_CARRIER_FL_NUM` — these either wouldn't be known before a flight or are direct components of the delay itself.
3. Drop rows with missing `TAIL_NUM`, `DEP_DEL15`, or `ARR_DEL15`.
4. Cast `QUARTER`, `MONTH`, `DAY_OF_MONTH`, `DAY_OF_WEEK`, `DEP_DEL15`, `ARR_DEL15` to categorical.
5. Convert `CRS_DEP_TIME` and `CRS_ARR_TIME` (scheduled times, in HHMM format) into minutes since midnight, then **cyclically encode** them as sin/cos pairs so the model sees 23:59 and 00:01 as close together rather than far apart.
6. Engineer `IS_DELAY` from `DEP_DEL15` / `ARR_DEL15`.
7. `TAIL_NUM` (the individual aircraft) is dropped for modeling — it has 3,600+ unique values and would blow up dimensionality under one-hot encoding.

Exploratory plots include delay-ratio bar charts by origin/destination state and a pie chart of the class balance.

## Models

### 1. Logistic Regression with L1 (LASSO) — `LogisticRegLassoDataTransform.ipynb`

Implemented **from scratch** (no `sklearn.linear_model`) as a `Logistic_Regression` class using batch gradient descent:
- Sigmoid-based probability estimation
- Gradient computation with an L1 penalty term (`lambda_ * sign(weight)`) added to encourage sparsity
- Manual accuracy/precision/recall/F1 computation from confusion-matrix counts

Categorical features (`QUARTER`, `MONTH`, `DAY_OF_MONTH`, `DAY_OF_WEEK`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `ORIGIN_STATE_NM`, `DEST`, `DEST_STATE_NM`) are one-hot encoded; `DISTANCE` and `CRS_ELAPSED_TIME` are min-max scaled. Data is split 80/10/10 into train/validation/test.

A grid search was run over:
- Learning rate: `0.1`, `0.01`
- Lambda (L1 penalty): `1`, `0.1`
- Iterations: `500`, `1000`

The best model (by validation accuracy) was selected and evaluated on the test set.

**Results:** Train accuracy 0.7302, Validation accuracy 0.8245, Test accuracy 0.7574. The report notes a precision/recall tradeoff: pushing precision toward 1 (to minimize false delay predictions) caused validation accuracy to collapse toward 40%, since ~74% of the data is the majority (non-delayed) class.

> Note: the top of this notebook imports `pytorch_tabnet` and `torch`, but neither is used anywhere in the executed cells — likely leftover from an earlier experiment.

### 2. Decision Tree & Random Forest — `DecisionTreeAndRandomForestClassifier_with_visuals.ipynb`

Uses `scikit-learn` directly (`DecisionTreeClassifier`, `RandomForestClassifier`, 100 estimators). Feature set for this notebook is a simpler subset: `ORIGIN`, `DEST`, `DAY_OF_WEEK`, `DEP_TIME`, `DEP_DELAY`, `ARR_DELAY` (one-hot encoded on `ORIGIN`/`DEST`, min-max scaled on `DEP_TIME`/`DEP_DELAY`), split 60/20/20 into train/validation/test.

**Results:**

| Model | Train Accuracy | Validation Accuracy | Test Accuracy |
|---|---|---|---|
| Decision Tree | 0.9925 | 0.8839 | 0.8860 |
| Random Forest | 0.9924 | 0.9146 | 0.9144 |

The notebook also visualizes the trained decision tree structure (`plot_tree`, depth-limited to 2 for readability) and plots accuracy/precision/recall/F1 side-by-side for both models.

## Results summary

| Model | Test Accuracy |
|---|---|
| Logistic Regression (L1) | 0.7574 |
| Decision Tree | 0.8860 |
| Random Forest | **0.9144** |

Per the report: the Decision Tree clearly overfits (99% train vs. 88% test), which Random Forest mitigates through bagging and feature randomization — giving it both the best generalization and the best test accuracy of the three.

## Conclusions & future work (from the report)

- Logistic Regression served as an interpretable baseline; Decision Trees demonstrated the importance of controlling model complexity; Random Forest gave the best overall performance while remaining reasonably interpretable.
- Training time was a bottleneck, especially for the from-scratch logistic regression's batch gradient descent — the report suggests mini-batch/stochastic gradient descent as a fix that would allow more extensive hyperparameter search.
- Suggested next steps: gradient boosting models (XGBoost, AdaBoost), incorporating external data (weather), leveraging `TAIL_NUM` for aircraft-specific signal, deploying the best model as an API for airline operations, and tracking real-time accuracy against future flights.

## Team contributions

- **Om Gor** — dataset preprocessing, feature engineering, logistic regression modeling
- **Rayyan Athar** — Decision Tree and Random Forest implementation and evaluation

## Running it

Both notebooks expect twelve monthly CSVs (`T_ONTIME_REPORTING.csv`, `T_ONTIME_REPORTING 2.csv`, … `T_ONTIME_REPORTING 12.csv`) in the working directory — only the first is currently in the repo. With all twelve present:

```bash
pip install pandas numpy matplotlib plotly scikit-learn imbalanced-learn
jupyter notebook
```

Then open either notebook and run all cells. (`LogisticRegLassoDataTransform.ipynb` also imports `torch` and `pytorch_tabnet`, though they're unused — install them or simply remove the import if you hit a `ModuleNotFoundError`.)

## Further reading

- [`412_Report.pdf`](./412_Report.pdf) — full written report with methodology and discussion
- [`VideoLink.txt`](./VideoLink.txt) — [project presentation video](https://www.youtube.com/watch?v=l4c2_j2tnQY)
