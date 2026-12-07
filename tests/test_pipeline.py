"""
tests/test_pipeline.py - Basic automated tests (coursework section 4).

Run:  python -m pytest -q

  * test_raw_schema                  input schema check on the raw CSV files
  * test_cleaning_fixes_zero_prices  preprocessing assertion
  * test_features_no_future_leakage  features at week t do not change if later weeks are removed
  * test_pipeline_output_shape       model predicts the correct shape / valid probabilities
  * test_saved_model_and_api         (if a trained model exists) the API returns a valid answer
"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import clean, load_raw, merge_products
from src.features import build_features
from src.pipeline import build_model

# These tests read the coursework CSVs, which are not in the repository (e.g. in CI).
pytestmark = pytest.mark.skipif(not config.CATALOGUE_FILE.exists() or not config.PRODUCTS_FILE.exists(),
                                reason="coursework data not available (set RETALIX_DATA_DIR)")


@pytest.fixture(scope="module")
def sample():
    cat, prod = load_raw(nrows=20000)
    cat, prod, _ = clean(cat, prod)
    return build_features(merge_products(cat, prod))


def test_raw_schema():
    cat, prod = load_raw(nrows=100)
    assert list(cat.columns) == config.RAW_CATALOGUE_COLUMNS
    assert list(prod.columns) == config.RAW_PRODUCT_COLUMNS
    assert set(cat["Status"].astype(str).unique()) <= {"RI", "RO"}
    assert cat["WeeksOut"].between(-24, 0).all()


def test_cleaning_fixes_zero_prices():
    cat, prod = load_raw(nrows=50000)
    cat.loc[cat.index[:5], "SalePriceIncVAT"] = 0.0
    cleaned, _, log = clean(cat, prod)
    assert (cleaned["SalePriceIncVAT"] > 0).all()
    assert log["zero_prices_fixed"] >= 5
    assert cleaned["SalePriceIncVAT"].notna().all()
    assert cleaned["price_was_zero"].sum() == log["zero_prices_fixed"]


def test_features_no_future_leakage(sample):
    # Take one product-edition, drop its last 5 weeks, rebuild: early-week features must be identical
    pk, ed = sample[["ProductKey", "CatEdition"]].iloc[0]
    one = sample[(sample.ProductKey == pk) & (sample.CatEdition == ed)]
    raw_cols = config.RAW_CATALOGUE_COLUMNS + ["Supplier", "HierarchyLevel1", "HierarchyLevel2", "DIorDOM", "Seasonal"]
    hist = sample[["ProductKey", "CatEdition", "prior_editions", "prev_discontinued", "prev_discontinued_known"]].drop_duplicates()
    full = build_features(one[raw_cols], hist)
    cut = build_features(one[raw_cols].iloc[:-5], hist)
    cols = ["ro_share_so_far", "status_switches", "price_change_pct", "forecast_to_actual"]
    pd.testing.assert_frame_equal(full[cols].iloc[: len(cut)].reset_index(drop=True), cut[cols].reset_index(drop=True))


def test_features_have_expected_columns(sample):
    missing = [c for c in config.INPUT_FEATURES if c not in sample.columns]
    assert not missing, missing
    assert not sample[config.INPUT_FEATURES].isna().any().any()


@pytest.mark.parametrize("name", ["logreg", "hgb"])
def test_pipeline_output_shape(sample, name):
    X, y = sample[config.INPUT_FEATURES], sample[config.TARGET].astype(int)
    model = build_model(name, **({"model__max_iter": 20} if name == "hgb" else {})).fit(X, y)
    proba = model.predict_proba(X.iloc[:100])
    assert proba.shape == (100, 2)
    assert np.allclose(proba.sum(1), 1)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_saved_model_and_api():
    if not (config.MODELS_DIR / "latest.json").exists():
        pytest.skip("no trained model yet - run python -m src.train")
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    body = {"ProductKey": 8108, "CatEdition": 95, "SpringSummer": False,
            "history": [{"WeeksOut": -3, "Status": "RO", "SalePriceIncVAT": 39.99,
                         "ForecastPerWeek": 100, "ActualsPerWeek": 120}]}
    r = client.post("/predict", json=body)
    assert r.status_code == 200, r.text
    assert 0 <= r.json()["probability_discontinued"] <= 1
    bad = client.post("/predict", json={**body, "history": [{"WeeksOut": -3}]})
    assert bad.status_code == 422  # schema validation rejects incomplete input
