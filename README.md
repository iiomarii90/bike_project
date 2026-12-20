# Bike Sharing Demand — End-to-End Machine Learning System
Benha National University · Faculty of Computer Science · Advanced Machine Learning group project

Hourly bike-rental **regression** (`count`), **classification** (`high_demand`: count ≥ 75th percentile of the development set = 259 rentals/h) and
**clustering** (operating-context profiles from time + weather only), with a Streamlit application and a REST API.

## 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
## 2. Dataset
Kaggle *Bike Sharing Demand* `train.csv` (Capital Bikeshare 2011–2012; original: Fanaee-T & Gama, UCI, CC BY 4.0). A copy is in `data/raw/train.csv`
(10,886 rows × 12 columns). Check the Kaggle competition rules/licence before redistributing.
`casual` and `registered` are leakage columns (casual + registered = count) and are never used as inputs.

## 3. Reproduce training (notebooks are the source of truth)
Percent-format sources are in `notebooks_src/`; executed notebooks are in `notebooks/`. Each run takes under 5 minutes on one CPU core; run them **in this order**:
```bash
python scripts/make_notebooks.py 01_data_audit_preprocessing_eda
python scripts/make_notebooks.py 02_regression 02b_regression_extension_final
python scripts/make_notebooks.py 03_classification 03b_classification_extension_final
python scripts/make_notebooks.py 04_clustering
python scripts/make_notebooks.py 05a_experiments_E01_E03 05b_experiments_E04_E05
python scripts/make_notebooks.py 06_bonus_challenges
python scripts/make_samples.py
```
Saved models are written to `models/` (full Pipelines: cleaning → feature engineering → preprocessing → estimator) and metrics to `results/`, figures to `reports/figures/`.
Random seed = 42 everywhere. Versions used: `results/environment.json`.

| Notebook | Content |
|---|---|
| 01 | problem definition, data audit, preprocessing, feature engineering/selection/PCA, 12-question EDA (Phase-1 notebook) |
| 02 / 02b | regression: Linear, Decision Tree, AdaBoost + Random Forest, XGBoost; E06, E07 |
| 03 / 03b | classification, class imbalance, threshold study; E06, E07 |
| 04 | K-Means++, hierarchical, DBSCAN; E08, E09 |
| 05a / 05b | E01 missing values, E02 outliers, E03 scaling, E04 features, E05 PCA |
| 06 | bonus: SHAP, auto model selection, robustness, dynamic threshold, drift monitoring |

## 4. Launch the application
```bash
streamlit run app/streamlit_app.py
```
Models load from `models/` — no retraining at start-up. Use `data/sample_inputs/*.csv` for batch tests (valid, missing values, unknown categories, invalid, extreme, reordered columns, missing required column).

## 5. REST API (bonus)
```bash
uvicorn bikeml.api:app --app-dir src --reload      # docs at http://127.0.0.1:8000/docs
```
Endpoints: `GET /health`, `GET /models`, `POST /predict`, `POST /predict/batch` (CSV upload).

## 6. Tests
```bash
python -m pytest -q tests
```

## 7. Evaluation protocol (short)
Chronological hold-out test (last 20 %, 2012-08-04 → 2012-12-19, used once); 5-fold GroupKFold by day (StratifiedGroupKFold for classification) on the development set with identical folds for all models;
GridSearchCV / RandomizedSearchCV for tuning; model selection on CV results only.

## 8. Key limitations
Single city, 2 years, labelled days 1–19 of each month only; observed rather than forecast weather; demand grew in 2012 so the test period has more high-demand hours (43 %) than the development set (25 %);
clusters overlap (silhouette ≈ 0.15); hierarchical clustering cannot assign new records (K-Means is used in the app).
