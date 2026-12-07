"""
pipeline.py - Preprocessing + model definitions (coursework sections 3 & 4).

Everything from raw engineered columns to a probability is ONE sklearn
Pipeline object, so:
  * cross-validation re-fits encoders/scalers inside each fold (no leakage),
  * the saved .joblib file contains the full transformation logic,
  * the API only needs `pipeline.predict_proba(df)`.
"""
from __future__ import annotations

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from sklearn.model_selection import KFold

from . import config


def _target_encoder() -> TargetEncoder:
    """TargetEncoder with reproducible internal cross-fitting.
    sklearn >= 1.9 wants a CV splitter; older versions use random_state."""
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):
        return TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=config.RANDOM_STATE))
    return TargetEncoder(target_type="binary", shuffle=True, random_state=config.RANDOM_STATE)
from .transformers import CategoryRelative, Winsorizer


def build_preprocessor() -> Pipeline:
    """Feature transformation steps.

    * Supplier / HierarchyLevel1 / HierarchyLevel2 have 1,468 / 220 / 29 levels.
      One-hot would create ~1,700 sparse columns, so we use TARGET ENCODING
      (sklearn's TargetEncoder uses internal cross-fitting to limit leakage).
    * DIorDOM has 2 levels -> ONE-HOT (drop one level, it is binary).
    * Flags are already 0/1 -> passthrough.
    * Money / volume columns are heavily right-skewed -> median imputation,
      winsorising (outlier capping), log1p, then StandardScaler.
    * Other numeric -> median imputation, winsorising, StandardScaler.
    Scaling matters for Logistic Regression (regularisation is scale-sensitive);
    tree models are unaffected by it, so one shared preprocessor is fair to both.
    """
    skewed = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("cap_outliers", Winsorizer()),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("cap_outliers", Winsorizer()),
        ("scale", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("target_enc", _target_encoder(), config.HIGH_CARD_CATS),
        ("one_hot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), config.LOW_CARD_CATS),
        ("binary", "passthrough", config.BINARY_FEATURES),
        ("skewed", skewed, config.SKEWED_FEATURES),
        ("numeric", numeric, config.OTHER_NUMERIC),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([
        ("category_relative", CategoryRelative()),
        ("columns", columns),
    ])


def build_model(name: str, **params) -> Pipeline:
    """Return preprocessing + classifier as one pipeline.

    logreg : Logistic Regression - simple, fast, interpretable baseline whose
             coefficients the replenishment team can read.
    hgb    : Histogram Gradient Boosting - tree ensemble that captures
             non-linear effects and interactions (e.g. 'RO' AND price drop),
             and scales to millions of rows.
    class_weight='balanced' compensates for the ~35% / 65% class split.
    """
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs",
                                 random_state=config.RANDOM_STATE)
    elif name == "hgb":
        clf = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                             random_state=config.RANDOM_STATE)
    else:
        raise ValueError(f"Unknown model '{name}'")
    pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
    if params:
        pipe.set_params(**params)
    return pipe


# Hyper-parameter search spaces (reported in the notebook / report)
SEARCH_SPACES = {
    # GridSearchCV: small, exhaustive grid for the linear model
    "logreg": {
        "model__C": [0.0001, 0.001, 0.01, 0.1, 1.0],
    },
    # RandomizedSearchCV: larger space for the boosted trees
    "hgb": {
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_iter": [200, 400],
        "model__max_leaf_nodes": [15, 31, 63, 127],
        "model__max_depth": [None, 6, 10],
        "model__min_samples_leaf": [20, 100, 500],
        "model__l2_regularization": [0.0, 0.1, 1.0],
    },
}
