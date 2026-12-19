# Hotel Cancellation Risk Manager
Booking-time cancellation prediction (binary classification) on the Hotel Booking Demand dataset, with a local Streamlit app. Requires Python 3.12 or newer. No deployment is needed; everything runs locally.

## Get the data
The dataset is not included. Download the Hotel Booking Demand CSV ([Antonio et al., 2019](https://doi.org/10.1016/j.dib.2018.11.126)) and save it as
`data/hotel_bookings.csv`. The app and tests need it.

## Run the app (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
The saved model (`models/best_model.joblib`) is included, so no training is needed to use the app.

## Run the tests
```powershell
python -m pytest -q
```

## Reproduce the results
```powershell
python train.py LogisticRegression
python train.py RandomForest
python train.py HistGradientBoosting
python train.py final                      # selection, test evaluation, figures, report text, saved model
python -m src.analysis                     # skewness, kurtosis, VIF, cleaning evidence
python experiments.py enc ordinal HGB      # also: RF, LR
python experiments.py other ordinal
python experiments.py cal ordinal          # calibration and threshold tables
```
Each training stage finishes in under five minutes on one CPU core.

## Rebuild documents (optional)
```powershell
pip install python-pptx nbformat nbconvert ipykernel playwright
python -m playwright install chromium
python screenshots.py                      # real app screenshots
python build_docs.py                       # report PDF (needs pandoc and LibreOffice) and slides
python make_nb.py
jupyter nbconvert --to notebook --execute --inplace notebooks/hotel_cancellation_analysis.ipynb
```

## Layout
| Path | Contents |
|---|---|
| `app.py`, `src/common.py` | Streamlit UI; features, validation, prediction, SHAP |
| `src/analysis.py` | Skewness, kurtosis, VIF, cleaning evidence |
| `train.py`, `experiments.py` | Training, evaluation, experiments |
| `notebooks/` | Executed analysis notebook |
| `models/` | Saved pipeline and metadata |
| `reports/` | Report (PDF, Markdown), figures, screenshots, experiment CSVs |
| `presentation/` | PowerPoint |
| `REQUIREMENTS_AUDIT.md`, `DATASET_INFO.md` | Requirement audit and dataset provenance |

Predictions are decision-support estimates, not guarantees that a booking will be canceled.
