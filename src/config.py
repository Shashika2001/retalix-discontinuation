"""
config.py - Central configuration for the Retalix product discontinuation pipeline.

Every path, constant and random seed lives here so the whole pipeline is
reproducible: change a value in one place and every script picks it up.

Note: this code was written with the help of an AI assistant (Claude) and then
reviewed and run by the student, as required by the coursework brief.
"""
from pathlib import Path
import os

# ---------------------------------------------------------------------------
# Paths (all relative to the project root, so the project can be zipped and
# run on any machine). RETALIX_DATA_DIR can override the raw-data location.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = Path(os.environ.get("RETALIX_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MONITORING_DIR = PROJECT_ROOT / "monitoring"

CATALOGUE_FILE = RAW_DATA_DIR / "CatalogueDiscontinuation.csv"
PRODUCTS_FILE = RAW_DATA_DIR / "ProductDetails.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Data split (time-based, because the business predicts the NEXT refresh)
#   * Editions 88-92 -> training (+ cross-validation)
#   * Edition 93     -> hold-out test set (most recent fully-labelled refresh)
#   * Edition 94     -> unlabelled "live" data: only WeeksOut -24..-13 exist
#                       and every row is flagged DiscontinuedTF=True, so the
#                       label is not trustworthy. Used to simulate monitoring.
# ---------------------------------------------------------------------------
TRAIN_EDITIONS = [88, 89, 90, 91, 92]
TEST_EDITIONS = [93]
LIVE_EDITIONS = [94]

TARGET = "DiscontinuedTF"
GROUP_COL = "ProductKey"     # rows of one product must not be split across CV folds

# Dtypes used when reading the 165 MB catalogue file (saves ~60% memory)
CATALOGUE_DTYPES = {
    "CatEdition": "int16",
    "SpringSummer": "bool",
    "ProductKey": "int32",
    "WeeksOut": "int8",
    "Status": "category",
    "SalePriceIncVAT": "float32",
    "ForecastPerWeek": "float32",
    "ActualsPerWeek": "float32",
    "DiscontinuedTF": "bool",
}
PRODUCT_DTYPES = {
    "ProductKey": "int32",
    "Supplier": "int32",
    "HierarchyLevel1": "int32",
    "HierarchyLevel2": "int32",
    "DIorDOM": "category",
    "Seasonal": "bool",
}

# ---------------------------------------------------------------------------
# Feature lists (decided in the feature-selection step, see the notebook)
# ---------------------------------------------------------------------------
# High-cardinality IDs -> target encoding
HIGH_CARD_CATS = ["Supplier", "HierarchyLevel1", "HierarchyLevel2"]
# Low-cardinality categoricals -> one-hot encoding
LOW_CARD_CATS = ["DIorDOM"]
# Binary flags -> passed through as 0/1
BINARY_FEATURES = ["SpringSummer", "Seasonal", "is_RO", "prev_discontinued_known", "price_dropped",
                   "price_was_zero"]
# Heavy right-skewed money / volume features -> winsorise + log1p + scale
SKEWED_FEATURES = [
    "SalePriceIncVAT", "ForecastPerWeek", "ActualsPerWeek", "weekly_revenue",
]
# Other numeric features -> winsorise + scale
OTHER_NUMERIC = [
    "WeeksOut", "weeks_observed", "ro_share_so_far", "status_switches",
    "price_change_pct", "forecast_change_1w", "forecast_to_actual",
    "actuals_rel_category", "price_rel_category",
    "prior_editions", "prev_discontinued",
]
MODEL_FEATURES = HIGH_CARD_CATS + LOW_CARD_CATS + BINARY_FEATURES + SKEWED_FEATURES + OTHER_NUMERIC
# Columns the pipeline receives (the two *_rel_category features are created
# inside the pipeline by CategoryRelative, so they are not inputs)
INPUT_FEATURES = [c for c in MODEL_FEATURES if c not in ("actuals_rel_category", "price_rel_category")]
# Columns deliberately DROPPED (feature selection):
#   ProductKey  - pure identifier; the model would memorise products, not learn patterns
#   CatEdition  - time index; future editions (95, 96...) are never seen in training
#   Status      - replaced by its numeric version is_RO
#   is_live     - bookkeeping flag for the unlabelled edition
DROPPED_COLUMNS = ["ProductKey", "CatEdition", "Status", "is_live"]

# Raw input schema expected by the model / API (used by the tests)
RAW_CATALOGUE_COLUMNS = list(CATALOGUE_DTYPES.keys())
RAW_PRODUCT_COLUMNS = list(PRODUCT_DTYPES.keys())


def ensure_dirs() -> None:
    """Create all output folders if they do not exist yet."""
    for d in (PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, EXPERIMENTS_DIR, MONITORING_DIR):
        d.mkdir(parents=True, exist_ok=True)
