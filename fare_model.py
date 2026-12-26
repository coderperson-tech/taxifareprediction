from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone


TARGET = "fare_aed"
SEED = 42
NUMERIC_FEATURES = [
    "distance_km",
    "trip_duration_min",
    "waiting_time_min",
    "toll_gates",
    "passengers",
    "moving_time_min",
    "average_speed_kmh",
    "airport_pickup",
]
CATEGORICAL_FEATURES = [
    "pickup_area",
    "time_of_day",
    "booking_method",
    "area_time_of_day",
    "booking_method_time_of_day",
]
AREA_MAP = {
    "downtown": "Downtown Dubai",
    "downtown dubai": "Downtown Dubai",
    "jvc": "Jumeirah Village Circle",
    "jumeirah village circle": "Jumeirah Village Circle",
    "dxb airport": "Dubai Airport",
    "dubai airport": "Dubai Airport",
}
BOOKING_MAP = {"app": "App", "street": "Street", "street hail": "Street"}
TIME_MAP = {
    "daytime": "Daytime",
    "evening peak": "Evening peak",
    "morning peak": "Morning peak",
    "night": "Night",
}


def canonicalize(series: pd.Series, aliases: dict[str, str]) -> pd.Series:
    return series.map(
        lambda value: aliases.get(str(value).strip().casefold(), str(value).strip())
        if pd.notna(value)
        else np.nan
    )


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic unit/category fixes and create fare-independent features."""
    data = raw.drop(columns=["trip_id", TARGET], errors="ignore").copy()
    data["pickup_area"] = canonicalize(data["pickup_area"], AREA_MAP)
    data["booking_method"] = canonicalize(data["booking_method"], BOOKING_MAP)
    data["time_of_day"] = canonicalize(data["time_of_day"], TIME_MAP)

    distance_in_meters = data["distance_km"] >= 1000
    data.loc[distance_in_meters, "distance_km"] /= 1000
    duration_in_seconds = data["trip_duration_min"] > 120
    data.loc[duration_in_seconds, "trip_duration_min"] /= 60

    moving = data["trip_duration_min"] - data["waiting_time_min"]
    data["moving_time_min"] = moving.clip(lower=0)
    data["average_speed_kmh"] = (
        data["distance_km"] / data["moving_time_min"] * 60
    ).where(data["moving_time_min"] > 0)
    data["airport_pickup"] = data["pickup_area"].eq("Dubai Airport").astype(float)
    area = data["pickup_area"].fillna("Missing").astype(str)
    time = data["time_of_day"].fillna("Missing").astype(str)
    booking = data["booking_method"].fillna("Missing").astype(str)
    data["area_time_of_day"] = area + " x " + time
    data["booking_method_time_of_day"] = booking + " x " + time
    return data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


class FareRegressor(BaseEstimator, RegressorMixin):
    """Keep deterministic cleaning and feature creation with the fitted model."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        features = prepare_features(X)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(features, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(prepare_features(X))


class TariffResidualRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, tariff_estimator, residual_estimator):
        self.tariff_estimator = tariff_estimator
        self.residual_estimator = residual_estimator

    def fit(self, X, y):
        self.tariff_estimator_ = clone(self.tariff_estimator).fit(X, y)
        residuals = np.asarray(y) - self.tariff_estimator_.predict(X)
        self.residual_estimator_ = clone(self.residual_estimator).fit(X, residuals)
        return self

    def predict(self, X):
        return self.tariff_estimator_.predict(X) + self.residual_estimator_.predict(X)


class WeightedEnsemble(BaseEstimator, RegressorMixin):
    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        self.estimators_ = [clone(estimator).fit(X, y) for estimator in self.estimators]
        return self

    def predict(self, X):
        predictions = np.column_stack([estimator.predict(X) for estimator in self.estimators_])
        return predictions @ np.asarray(self.weights)
