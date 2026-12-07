"""
transformers.py - Custom scikit-learn transformers used inside the pipeline.

Putting these steps INSIDE the sklearn Pipeline means they are fitted on the
training folds only (no leakage into validation / test data) and are saved
with the model, so the deployed API applies exactly the same transformations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CategoryRelative(BaseEstimator, TransformerMixin):
    """Adds actuals_rel_category and price_rel_category.

    Domain insight: a product selling 20 units/week is a star in 'sofas' but a
    failure in 'batteries'. Dividing by the median of its product type
    (HierarchyLevel1), learned on training data, makes demand comparable
    across categories.
    """

    def __init__(self, group_col: str = "HierarchyLevel1"):
        self.group_col = group_col

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        g = X.groupby(self.group_col)
        self.actuals_median_ = g["ActualsPerWeek"].median().to_dict()
        self.price_median_ = g["SalePriceIncVAT"].median().to_dict()
        self.global_actuals_ = float(X["ActualsPerWeek"].median())
        self.global_price_ = float(X["SalePriceIncVAT"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        a = X[self.group_col].map(self.actuals_median_).fillna(self.global_actuals_)
        p = X[self.group_col].map(self.price_median_).fillna(self.global_price_)
        X["actuals_rel_category"] = (X["ActualsPerWeek"] / (a + 1)).astype("float32")
        X["price_rel_category"] = (X["SalePriceIncVAT"] / (p + 1)).astype("float32")
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(list(input_features) + ["actuals_rel_category", "price_rel_category"], dtype=object)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Outlier handling: cap each numeric column at learned quantiles.

    EDA showed extreme values (e.g. a forecast of 163,758 units/week where the
    median is 47). Capping at the 0.5th / 99.5th percentile of the TRAINING
    data keeps every row (no information thrown away) while stopping a few
    extreme values from dominating Logistic Regression coefficients.
    """

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype="float64")
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
