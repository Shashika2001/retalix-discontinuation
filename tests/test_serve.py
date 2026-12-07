"""
tests/test_serve.py - Feature code and online API tests that need NO coursework data.

They use the committed model artefacts (models/) and a tiny synthetic
ProductDetails table, so they run in CI as well as locally.

  * feature logic on hand-made weekly rows (expected values worked out by hand)
  * the batch and online feature paths give identical features
  * POST /predict: valid input, invalid values, missing fields, unknown product
  * GET /health, /model-info, /stats and the SQLite request log
"""
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config
from src.features import build_features
from src.predict import features_from_history, features_from_rows, history_for, predict_frame

PRODUCTS = pd.DataFrame({
    "ProductKey": [8108, 5, 999001], "Supplier": [13194, 13194, 1], "HierarchyLevel1": [80445, 80445, 2],
    "HierarchyLevel2": [28611, 28611, 3], "DIorDOM": ["DOM", "DOM", "DI"], "Seasonal": [False, False, True],
}).astype({"ProductKey": "int32", "Supplier": "int32", "HierarchyLevel1": "int32", "HierarchyLevel2": "int32"})

WEEKS = [  # one product, four weeks: RI, RO, RO, RI ; price cut from 50 to 40 ; a £0 price in week -3
    {"WeeksOut": -4, "Status": "RI", "SalePriceIncVAT": 50.0, "ForecastPerWeek": 100.0, "ActualsPerWeek": 99.0},
    {"WeeksOut": -3, "Status": "RO", "SalePriceIncVAT": 0.0, "ForecastPerWeek": 80.0, "ActualsPerWeek": 79.0},
    {"WeeksOut": -2, "Status": "RO", "SalePriceIncVAT": 40.0, "ForecastPerWeek": 60.0, "ActualsPerWeek": 59.0},
    {"WeeksOut": -1, "Status": "RI", "SalePriceIncVAT": 40.0, "ForecastPerWeek": 60.0, "ActualsPerWeek": 59.0},
]
VALID = {"ProductKey": 8108, "CatEdition": 95, "SpringSummer": False,
         "history": [{"WeeksOut": -13, "Status": "RO", "SalePriceIncVAT": 39.99,
                      "ForecastPerWeek": 180, "ActualsPerWeek": 240}]}


@pytest.fixture(scope="module")
def art():
    meta_file = json.loads((config.MODELS_DIR / "latest.json").read_text())["metadata"]
    meta = json.loads((config.MODELS_DIR / meta_file).read_text())
    return {"model": joblib.load(config.PROJECT_ROOT / meta["model_paths"][meta["chosen_model"]]),
            "meta": meta, "history": pd.read_csv(config.MODELS_DIR / "product_history.csv"),
            "products": PRODUCTS}


# ------------------------------------------------------------------ feature code
def test_snapshot_features_by_hand(art):
    f = features_from_history(5, 95, False, WEEKS, art).set_index("WeeksOut")
    assert f["is_RO"].tolist() == [0, 1, 1, 0]
    assert f["weeks_observed"].tolist() == [1, 2, 3, 4]
    assert f["ro_share_so_far"].tolist() == pytest.approx([0, 1 / 2, 2 / 3, 2 / 4])
    assert f["status_switches"].tolist() == [0, 1, 1, 2]
    # a £0 price is flagged and left missing for the pipeline's imputer, never used as 0
    assert f["price_was_zero"].tolist() == [0, 1, 0, 0]
    assert np.isnan(f.loc[-3, "SalePriceIncVAT"])
    assert f.loc[-1, "price_change_pct"] == pytest.approx(40 / 50 - 1)
    assert f.loc[-1, "price_dropped"] == 1
    assert f.loc[-4, "forecast_to_actual"] == pytest.approx(100 / (99 + 1))
    assert f.loc[-4, "weekly_revenue"] == pytest.approx(50 * 99)


def test_features_do_not_use_future_weeks(art):
    full = features_from_history(5, 95, False, WEEKS, art)
    cut = features_from_history(5, 95, False, WEEKS[:2], art)
    cols = ["ro_share_so_far", "status_switches", "price_change_pct", "forecast_change_1w"]
    pd.testing.assert_frame_equal(full[cols].iloc[:2].reset_index(drop=True), cut[cols].reset_index(drop=True))


def test_history_for_new_edition_uses_only_earlier_editions(art):
    h = art["history"]
    pk = int(h["ProductKey"].value_counts().idxmax())
    past = h[h["ProductKey"] == pk]
    new_ed = int(past["CatEdition"].max()) + 1
    got = history_for(pd.DataFrame({"ProductKey": [pk], "CatEdition": [new_ed]}), art).iloc[0]
    assert got["prior_editions"] == len(past)
    # an edition already in the table keeps its stored values
    first = past.sort_values("CatEdition").iloc[0]
    kept = history_for(pd.DataFrame({"ProductKey": [pk], "CatEdition": [int(first.CatEdition)]}), art).iloc[0]
    assert kept["prior_editions"] == first["prior_editions"] == 0


def test_batch_and_online_paths_agree(art):
    rows = pd.DataFrame(WEEKS).assign(ProductKey=5, CatEdition=95, SpringSummer=False)
    batch, unknown = features_from_rows(rows, art)
    online = features_from_history(5, 95, False, WEEKS, art)
    assert unknown == []
    pd.testing.assert_frame_equal(batch[config.INPUT_FEATURES].reset_index(drop=True),
                                  online[config.INPUT_FEATURES].reset_index(drop=True), check_dtype=False)
    p = predict_frame(batch, art)
    assert p.shape == (4, 2) and p["probability"].between(0, 1).all()


def test_batch_skips_unknown_products(art):
    rows = pd.DataFrame(WEEKS[:1]).assign(ProductKey=424242, CatEdition=95, SpringSummer=False)
    feats, unknown = features_from_rows(pd.concat([rows, rows.assign(ProductKey=5)]), art)
    assert unknown == [424242] and feats["ProductKey"].tolist() == [5]


def test_batch_rejects_missing_columns(art):
    with pytest.raises(ValueError, match="Missing required columns"):
        features_from_rows(pd.DataFrame(WEEKS).drop(columns="Status").assign(ProductKey=5, CatEdition=95,
                                                                              SpringSummer=False), art)


# ------------------------------------------------------------------ online API
@pytest.fixture(scope="module")
def client(art, tmp_path_factory):
    import serve.app as srv
    db = tmp_path_factory.mktemp("log") / "requests.db"
    mp = pytest.MonkeyPatch()
    mp.setattr(srv, "load_artifacts", lambda: art)
    mp.setitem(srv.settings["serving"], "request_log_db", str(db))
    with TestClient(srv.app) as c:
        c.db = db
        yield c
    mp.undo()


def test_health_and_model_info(client, art):
    assert client.get("/health").json() == {"status": "ok", "model_version": art["meta"]["version"],
                                            "model": art["meta"]["chosen_model"]}
    info = client.get("/model-info").json()
    assert info["model_version"] == art["meta"]["version"]
    assert info["training_date_utc"].startswith(art["meta"]["run_id"][:4])


def test_predict_valid(client, art):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability_discontinued"] <= 1
    assert body["predicted_discontinued"] == (body["probability_discontinued"] >= body["threshold"])
    assert body["model_version"] == art["meta"]["version"] and body["WeeksOut"] == -13


def test_predict_is_logged(client):
    client.post("/predict", json=VALID)
    with sqlite3.connect(client.db) as c:
        row = c.execute("SELECT model_version, probability, latency_ms, request_json, features_json "
                        "FROM requests ORDER BY id DESC LIMIT 1").fetchone()
    assert row[0] and 0 <= row[1] <= 1 and row[2] > 0
    assert json.loads(row[3])["ProductKey"] == 8108
    assert set(config.INPUT_FEATURES) <= set(json.loads(row[4]))
    stats = client.get("/stats").json()
    assert stats["requests_logged"] >= 1 and stats["latency_ms_p95"] >= stats["latency_ms_p50"]


@pytest.mark.parametrize("change", [
    {"history": [{**VALID["history"][0], "Status": "MAYBE"}]},           # not RI/RO
    {"history": [{**VALID["history"][0], "SalePriceIncVAT": -1}]},       # negative price
    {"history": [{**VALID["history"][0], "WeeksOut": 3}]},               # after the refresh
    {"history": []},                                                     # no weeks
    {"history": [VALID["history"][0]] * 2},                              # duplicate week
    {"ProductKey": "abc"},                                               # wrong type
    {"unexpected": 1},                                                   # unknown field
])
def test_predict_invalid_input(client, change):
    assert client.post("/predict", json={**VALID, **change}).status_code == 422


@pytest.mark.parametrize("missing", ["ProductKey", "CatEdition", "SpringSummer", "history"])
def test_predict_missing_top_level_field(client, missing):
    body = {k: v for k, v in VALID.items() if k != missing}
    r = client.post("/predict", json=body)
    assert r.status_code == 422 and missing in r.text


def test_predict_missing_week_field(client):
    week = {k: v for k, v in VALID["history"][0].items() if k != "ActualsPerWeek"}
    r = client.post("/predict", json={**VALID, "history": [week]})
    assert r.status_code == 422 and "ActualsPerWeek" in r.text


def test_predict_unknown_product(client):
    assert client.post("/predict", json={**VALID, "ProductKey": 123456789}).status_code == 404
