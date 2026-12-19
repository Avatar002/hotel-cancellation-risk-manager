# Requirements audit

Statuses: Completed, Completed after changes, Not applicable, Still incomplete. Verified by running the notebook, test suite, app and screenshot capture (see README).

## 01 Problem Definition & Data Understanding

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Load actual CSV, random records, dimensions, columns, dtypes, statistics, unique values | Completed | notebook §1; reports/final_report.md 'Data' | None known |
| Identify numerical/categorical variables and target | Completed after changes | reports/variable_types.csv; final_report 'Variable types and data quality' | None known |
| Target frequencies and distribution chart | Completed | final_report.md 'Data'; figures/target.png | None known |
| Identify identifiers and leakage features | Completed | final_report.md 'Leakage'; notebook §5 | None known |
| Explain real-world problem, why ML, success criteria | Completed after changes | final_report 'Problem' and 'Why machine learning' | None known |

## 02 Data Cleaning

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Missing values: counts, reasons, imputation strategy | Completed | final_report.md 'Cleaning'; notebook §2 | None known |
| Duplicates: investigation, effect on target, removal, sizes | Completed | final_report.md 'Duplicates'; reports/exp_dedup.csv | None known |
| Invalid values and outliers with IQR/domain checks | Completed | final_report 'Cleaning'; notebook §3 (IQR on ADR, domain checks); figures/dist_*.png | Z-score not used; IQR applied to ADR only |
| Before and after data-quality evidence | Completed after changes | reports/cleaning_before_after.csv; final_report 'Variable types and data quality' | None known |

## 03 Exploratory Data Analysis

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Numeric histograms and boxplots | Completed | figures/dist_*.png | None known |
| Skewness and kurtosis | Completed after changes | reports/skew_kurtosis.csv; figures/skewness.png; notebook §4b; final_report 'Skewness, kurtosis and VIF' | None known |
| Categorical count plots and rare-category analysis | Completed after changes | figures/count_plots.png; reports/rare_categories.csv | None known |
| Bivariate analysis against target | Completed | figures/rate_*.png, dist_*.png; notebook §4 | None known |
| Correlation heatmap | Completed | figures/correlation.png | None known |
| VIF multicollinearity analysis | Completed after changes | reports/vif.csv; notebook §4b; final_report 'Skewness, kurtosis and VIF' | Computed on continuous/count inputs only, by design |
| At least three evidence-based findings | Completed | final_report.md 'EDA findings' (lead time, deposit type, market segment) | None known |

## 04 Data Preprocessing

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Stratified train/test split with untouched test set, no leakage | Completed | train.py; grouped stratified split | None known |
| Imputation, encoding, scaling, unseen categories in a Pipeline | Completed | train.py pipe(); tests/test_project.py unknown-category test | None known |
| Feature engineering with with/without comparison | Completed | src/common.py; reports/exp_engineered.csv | None known |
| Complete pipeline saved | Completed | models/best_model.joblib | None known |

## 05 Build & Train Models

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Three algorithms with default baselines | Completed | reports/model_comparison.csv | None known |
| Training/prediction time | Completed | model_comparison.csv fit_s, predict_s | None known |
| Cross-validation mean and standard deviation | Completed after changes | reports/model_comparison.csv (*_std columns); final_report 'Model comparison with variability' | None known |
| Randomized hyperparameter tuning with equal budgets | Completed | train.py SPACE, n_iter=8 for all | None known |
| Class imbalance handling | Completed | class_weight searched for LR and RF; no resampling used | None known |

## 06 Evaluation, Error Analysis & Reliability

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Metrics and curves on test set used once | Completed | models/model_metadata.json; figures/confusion_matrix, roc_curve, pr_curve | None known |
| Error analysis | Completed after changes | reports/error_by_group.csv, error_summary.csv; figures/score_distribution.png; final_report 'Extended error analysis' | Reasons for errors are hypotheses, not tested causes |
| Calibration assessment | Completed | figures/calibration_compare.png; reports/exp_calibration.csv | None known |
| Threshold selection with business trade-off | Completed | reports/exp_thresholds.csv; hypothetical 2:1 cost | None known |

## 07 Explainable AI

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Global SHAP and importance | Completed | figures/shap_summary.png, importance.png | None known |
| Local explanations in plain language | Completed | app.py Explainability page; tests/test_project.py additivity test | None known |
| Limitations of explanations | Completed | final_report.md 'Explainability' | None known |

## 08 Application & Deployment

| Requirement | Status | Where satisfied | Remaining limitation |
|---|---|---|---|
| Streamlit app with five pages and input validation | Completed | app.py; src/common.py validate(); 15 tests | None known |
| Application screenshots | Completed after changes | reports/screenshots/*.png; report 'Application Description and Implementation'; deck slides | None known |
| Deployment to Streamlit Community Cloud | Not applicable | Online deployment was explicitly waived; local run instructions in README | None known |
| Report PDF, PowerPoint, notebook | Completed after changes | reports/final_report.pdf (27 pages), final_report.md, presentation/project_presentation.pptx, notebooks/*.ipynb | None known |
