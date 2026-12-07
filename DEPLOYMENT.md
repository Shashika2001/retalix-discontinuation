# Deployment – Retalix product discontinuation model

The model is served in two ways. A **weekly batch job** scores every product in the live edition; it is
the main path. An **online HTTP API** handles single-product, on-demand questions. Both run in one Docker
image, in the cloud, and both use the same feature code.

## 1. Serving mode decisions

### 1.1 Batch vs. online → hybrid, batch first

| Question | Answer for this project |
|---|---|
| How often does new input data arrive? | Once a week: one row per product per week before the refresh (`WeeksOut`). |
| Who uses the prediction, and when? | The replenishment team plans run-downs and clearance over weeks, not seconds. |
| Is the input set finite? | Yes: about 30,000 products in the live edition (29,693 in edition 94). |
| Does latency matter? | Not for planning. It matters a little for an interactive "what if" lookup. |

**Decision.** Batch is the primary mode. `batch_predict.py` scores the whole live edition after each
weekly data load and writes one file per run. That covers about 30,000 products in a few seconds, so
throughput is not a problem.

An online API (`serve/app.py`) is kept for ad-hoc questions, such as scoring a product from a history
typed in by a planner, or giving another system a live lookup. It returns in milliseconds.

This is the "hybrid" pattern: the common query, *this week's risk list*, is precomputed. The API
answers the rest.

### 1.2 Cloud vs. edge → cloud

- The model is small (about 1.3 MB, Histogram Gradient Boosting). Size does not force cloud.
- Each prediction needs **shared reference data**: the product attributes table and each product's
  history from earlier editions. That data is central and updated weekly, so it belongs in one place.
- Users are office-based planners with network access. There is no offline requirement, no
  network-latency problem at weekly cadence, and no personal data to keep on a device.

**Decision:** cloud, as one container. No edge build, so no quantisation or ONNX export is needed.
Converting to ONNX would only be worth it if the model had to run inside a store till or a mobile app.

### 1.3 Streaming / "recent activity" features → not needed

The features use two kinds of history:

1. **Within the current edition:** RO share so far, status switches, price change since the first
   week, the week-on-week forecast change. These come from **weekly** rows, not events within the
   last minutes.
   - Batch: computed from the week's input file.
   - Online: the caller sends the product's weekly rows so far in the request body (`history`).
2. **From earlier editions:** `prior_editions` and `prev_discontinued`. These change once per
   refresh. They come from `models/product_history.csv`, which is precomputed by `src.prepare` and
   loaded into memory once at startup.

So no streaming stack (Kafka, Flink) is needed.

**Future step, only if** an upstream system needs real-time lookups without sending the history: keep
each product's last 24 weekly rows in a key-value store (Redis, or a database table keyed by
`ProductKey` and `CatEdition`), updated by the weekly load. The API would then read them in one call.

## 2. One feature path (no training/serving skew)

All feature logic lives in **`src/features.py`** (`build_features`). It is used by:

| Caller | How it builds features |
|---|---|
| Training (`src/prepare.py`) | `build_features(df, history)` |
| Online API (`serve/app.py`) | `src.predict.features_from_history` → `build_features` |
| Batch (`batch_predict.py`) | `src.predict.features_from_rows` → `build_features` |

Encoding, imputation, outlier caps and scaling are inside the saved scikit-learn pipeline. A model
file therefore carries its own preprocessing.

## 3. Pre-deployment gate

`python evaluate.py` evaluates the deployed model on the held-out edition 93. It writes
`reports/eval_report.md` and `reports/eval_report.json`, then exits with a non-zero code if:

- the model does not beat the zero-rule baseline on both accuracy and F1; or
- any **critical slice** has F1 below `gate.min_slice_f1`, or more than `gate.max_slice_f1_drop`
  below the overall F1. Both thresholds are in `config.yaml`.

`deploy_local.sh` and the CI workflow run this gate before anything is built or started.

## 4. Running locally

```bash
source .venv/bin/activate
export RETALIX_DATA_DIR="/path/to/folder/with/the/csv/files"
./deploy_local.sh                          # tests + gate + docker compose up (API on :8000)
curl -s localhost:8000/health
python batch_predict.py --input "$RETALIX_DATA_DIR/CatalogueDiscontinuation.csv" --edition 94
```

To check a fresh image end to end, run `./scripts/smoke_test.sh`. It builds the image, starts a
temporary container, calls `/health` and `/predict` (valid and invalid input), then removes the
container.

The container reads `ProductDetails.csv` from a read-only volume (`RETALIX_DATA_DIR`). No data is baked
into the image.

## 5. Monitoring

| What | Where |
|---|---|
| Every online request: inputs, engineered features, probability, prediction, model version, latency, timestamp | SQLite, `monitoring/serve/requests.db` |
| Every batch run: row count, runtime, output file, positive rate | `monitoring/serve/batch_runs.csv` |
| Latency p50 / p95 | `GET /stats`, and `python monitor.py` |
| Input and prediction drift against the training reference sample (PSI) | `python monitor.py`, which prints a WARNING and exits with code 2 on drift |

PSI levels: below 0.1 is stable, 0.1–0.25 is watch, above 0.25 is drift. These levels and the
minimum sample size are set in `config.yaml`.

Online requests always describe "this week", so `monitor.py` resamples the training reference to the
same mix of week and season before comparing. Week and season are therefore not reported as drift.

**Caveat:** PSI on `Supplier` (about 1,400 values) is inflated when there are only a few hundred
requests. Read it alongside the department and prediction PSI, or check a full batch run with
`--batch`.

**What it found on edition 94.** We replayed 300 real product histories through the container. The
monitor flagged drift in department (PSI 4.3), supplier and product type, and in the predicted
probabilities (PSI 1.7). The batch file showed the same: prediction PSI 1.2, mean probability 0.30
against 0.37 in training. This matches `src/monitor.py`: edition 94 has a different department mix,
so the model should be retrained once its outcomes are known.

**Why this matters.** Zillow Offers' price models kept buying houses after the market turned, and
the error was caught too late. Here, the drift check compares this week's inputs and scores with
training. A shift in department mix or in the score distribution is therefore flagged before the
team acts on a stale model.

## 6. Rollback

Every model version is kept in `models/`. `models/latest.json` names the deployed one.

```bash
python rollback.py --list                  # show versions, mark the deployed one
python rollback.py                         # switch to the previous full (non-quick) version
python rollback.py --to v1.0.0_20261126_172944
docker compose restart api                 # the container mounts ./models, so a restart picks it up
```

Each switch is recorded in `models/deploy_history.json`.

## 7. CI/CD

`.github/workflows/deploy.yml` runs on every push and pull request:

1. Install the pinned requirements (`requirements-serve.txt`) plus the test tools.
2. Run `pytest`. Tests that need the real coursework data are skipped when it is absent, as it is on
   GitHub. The serving tests use a small synthetic product table.
3. Run the evaluation gate. Without the data, it uses `--gate-only` mode, which re-checks the committed
   `reports/eval_report.json` against `config.yaml`. It also checks that the report belongs to the
   model version in `models/latest.json`, so a stale report cannot pass.
4. Build the Docker image.

The workflow stops there. Nothing is pushed and no cloud credentials are used.

## 8. Deploying to the cloud

The cloud provider has not been chosen yet. The exact commands will be added here once it is.
