# Retalix – Product Discontinuation Prediction 

End-to-end, reproducible ML pipeline that predicts, at any week before a range refresh, which products
will be **discontinued** after the refresh. Includes data cleaning, EDA, feature engineering, two tuned
models, cross-validation, a versioned model, a REST API / web page, monitoring and tests.

## Quick start (summary of the steps)

Run every command from the project folder (the one that contains `src/` and `app/`).

| # | Step | Command | Needed? |
|---|---|---|---|
| 1 | Create the environment (once) | `python -m venv .venv` then `pip install -r requirements.txt` | First time only |
| 2 | Activate the environment | `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) | Every new terminal |
| 3 | Point to the data | copy the 3 data files into `data/raw/`, **or** `export RETALIX_DATA_DIR="/path/to/data/folder"` | Every new terminal if you use `export` |
| 4 | Prepare the data (≈10 s) | `python -m src.prepare` | Once, or when the data changes |
| 5 | Train the models (≈12 min) | `python -m src.train` (fast demo: `--quick`) | Optional: a trained model is already in `models/` |
| 6 | Run the tests | `python -m pytest -q` | Optional |
| 7 | Run monitoring | `python -m src.monitor` | Optional |
| 8 | Start the web app / API | `uvicorn app.main:app --port 8000` | To use the model |
| 9 | Open it in a browser | http://127.0.0.1:8000/ (web page) · http://127.0.0.1:8000/docs (API) | Stop the server with `Ctrl+C` |

Minimal run (Linux/macOS), using the model that is already trained:
```bash
cd "retalix_discontinuation"
source .venv/bin/activate
export RETALIX_DATA_DIR="/path/to/folder/with/the/csv/files"   # skip if the files are in data/raw/
python -m src.prepare
uvicorn app.main:app --port 8000
```

Common problems:
* `FileNotFoundError: ... data/raw/CatalogueDiscontinuation.csv` → the data files are not in `data/raw/`
  and `RETALIX_DATA_DIR` is not set in this terminal (step 3).
* `address already in use` → a server is already running on port 8000: stop it with `Ctrl+C`,
  or start on another port (`--port 8001`).
* After `python -m src.train --quick`, the quick model becomes the deployed one. Point `models/latest.json`
  back at `metadata_v1.0.0_20261126_172944.json` and restart the server.

Full details of each step are in section 3.

**Production deployment** (Docker, batch job, evaluation gate, monitoring, rollback, CI) is
described in [DEPLOYMENT.md](DEPLOYMENT.md): `./deploy_local.sh` runs the tests and the gate, then
starts the API with docker compose.


---

## 1. Project structure

```
retalix_discontinuation/
├── data/
│   ├── raw/                  <- put CatalogueDiscontinuation.csv, ProductDetails.csv, DataDictionary.xlsx here
│   └── processed/            <- features.parquet (created by step 3)
├── src/
│   ├── config.py             all paths, seeds, splits, feature lists
│   ├── data.py               ingestion, data-quality report, cleaning, merge, time split
│   ├── features.py           feature engineering (no future leakage)
│   ├── transformers.py       custom sklearn steps: CategoryRelative, Winsorizer (outliers)
│   ├── pipeline.py           preprocessing + Logistic Regression / Gradient Boosting, search spaces
│   ├── prepare.py            STEP A: raw CSV -> features.parquet
│   ├── train.py              STEP B: tune, cross-validate, test, save versioned model + plots + logs
│   ├── evaluate.py           metrics and result plots
│   ├── predict.py            load model, build features for new data, predict
│   └── monitor.py            drift (PSI) + performance monitoring
├── app/main.py               FastAPI REST API
├── app/static/index.html     web page (HTML/CSS/JS) served at /
├── tests/test_pipeline.py    schema, cleaning, leakage, prediction-shape and API tests
├── notebooks/Retalix_Discontinuation_Pipeline.ipynb   full narrative + outputs (EDA -> monitoring)
├── models/                   versioned .joblib models, metadata_*.json, latest.json, reference data
├── experiments/              experiment_log.csv, tuning tables, CV fold results, training log
├── reports/                  figures/, data_quality.json, feature importance, coefficients
├── monitoring/               prediction_log.csv, drift_report.csv, drift_psi.png, summaries
└── requirements.txt
```

## 2. Results (model version `v1.0.0_20261126_172944`)

Test set = catalogue edition 93 (the most recent refresh with real outcomes), never used for training or tuning.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline: "discontinued if Status == RO" | 0.816 | 0.640 | 0.718 | 0.795 | 0.754 |
| Logistic Regression (C=0.1) | 0.939 | 0.903 | 0.847 | 0.795 | 0.820 |
| **Gradient Boosting (deployed)** | **0.957** | **0.921** | **0.920** | 0.768 | **0.837** |

At 24 weeks before the refresh the planners' Status gives ROC-AUC 0.65; the model gives 0.91.

---

## 3. Step-by-step: build and run it yourself

### Step 1 – Set up Python (once)
```bash
cd retalix_discontinuation
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2 – Put the data in place
Copy the three data files (`CatalogueDiscontinuation.csv`, `ProductDetails.csv`, `DataDictionary.xlsx`) into `data/raw/`
(or set the environment variable `RETALIX_DATA_DIR` to the folder that holds them).

### Step 3 – Prepare the data (≈15 s)
```bash
python -m src.prepare
```
Loads the 3.6 M-row catalogue with memory-saving dtypes, runs the data-quality report, cleans it
(fixes the 12,880 £0 prices, standardises text, marks edition 94 as unlabelled "live" data), joins the
product details and builds every engineered feature. Output: `data/processed/features.parquet`,
`reports/data_quality.json`, `models/product_history.csv`.

### Step 4 – Train, tune and evaluate (≈12 min on 4 cores; `--quick` ≈2 min)
```bash
python -m src.train            # full run
python -m src.train --quick    # small sample, for a fast demo
```
Note: every run becomes the deployed model via `models/latest.json`. After a `--quick` demo, point
`latest.json` back at the full-run metadata file (`metadata_v1.0.0_20261126_172944.json`).
1. Time split: editions 88–92 train, 93 test, 94 live.
2. Tuning on a 15% product sample: GridSearchCV for Logistic Regression, RandomizedSearchCV (12 draws) for Gradient Boosting, 3-fold StratifiedGroupKFold, scoring PR-AUC.
3. 5-fold StratifiedGroupKFold CV (grouped by product) **and** forward-chaining temporal CV.
4. Decision threshold = max F1 on out-of-fold predictions.
5. Refit on all training data, test on edition 93, compare with the Status baseline.
6. Save `models/discontinuation_<model>_v1.0.0_<run>.joblib`, `metadata_*.json`, `latest.json`, plots in `reports/figures/`, logs in `experiments/`.

### Step 5 – Run the tests
```bash
python -m pytest -q
```

### Step 6 – Open the notebook (full walkthrough)
```bash
jupyter notebook notebooks/Retalix_Discontinuation_Pipeline.ipynb
```
It walks through every stage of the pipeline, from EDA to monitoring, with outputs and interpretation. By default it loads the last
training run; set `RUN_TRAINING = True` (and `QUICK = True` for speed) in section 8 to retrain from inside it.

### Step 7 – Deploy the model as an API / web app
```bash
uvicorn app.main:app --port 8000
```
* http://127.0.0.1:8000/ – web page: type a ProductKey (e.g. 11 = discontinued in 93, 9 = kept), pick edition 93 or 94, get a prediction. A link like `/?product=11&edition=93` opens straight on a result
* http://127.0.0.1:8000/docs – Swagger UI to try `/predict` with your own weekly history
* `GET /health`, `GET /model-info`, `GET /monitoring`

Example call:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"ProductKey":8108,"CatEdition":95,"SpringSummer":false,"history":[{"WeeksOut":-13,"Status":"RO","SalePriceIncVAT":39.99,"ForecastPerWeek":180,"ActualsPerWeek":240}]}'
```

### Step 8 – Monitor
```bash
python -m src.monitor
```
Scores edition 94 as if it were production data and writes `monitoring/drift_report.csv`,
`monitoring/drift_psi.png`, `monitoring/performance_by_week_ed93.csv` and `monitoring/monitoring_summary.json`
(PSI per feature, prediction drift, performance vs CV, retrain alert). The API also logs every call to
`monitoring/prediction_log.csv` and summarises it at `/monitoring`.

---

## 4. Key design decisions

| Decision | Why |
|---|---|
| Binary classification on **weekly snapshots** | predictions are needed at any point before the refresh; `WeeksOut` is a feature |
| Edition 94 excluded from training | only weeks −24…−13 and 100% "discontinued" – a placeholder label |
| **Time-based** test (edition 93) + temporal CV | the business always predicts a *future* refresh |
| CV **grouped by ProductKey** | 24 rows per product would otherwise leak between folds |
| £0 prices imputed (same edition → other editions → category median) + `price_was_zero` flag | a £0 price is a data error, and zero-price rows are discontinued 62% vs 34% |
| Outliers capped (winsorised 0.5/99.5%) inside the pipeline | keeps real extreme products, caps learned on training folds only |
| Target encoding for Supplier / Hierarchy | 1,468 + 220 + 29 levels – one-hot would add ~1,700 columns |
| log1p + StandardScaler on money/volume | extreme right skew; LR regularisation is scale-sensitive |
| Feature crosses `forecast_to_actual`, `weekly_revenue`, category-relative demand | planner optimism vs reality (U-shaped risk), money a line earns, demand relative to its category |
| Dropped `ProductKey`, `CatEdition` | identifier / time index – would not generalise |
| class_weight="balanced", judged on PR-AUC & F1 | 34% positives; accuracy is misleading |
| Logistic Regression vs Gradient Boosting | explainable linear baseline vs non-linear, interaction-aware trees |
| Chose Gradient Boosting | best on test and grouped CV; LR slightly better on temporal CV with little data – kept as challenger |
| Threshold 0.64 (max F1, out-of-fold) | can be lowered to catch more discontinuations if clearance costs dominate |


