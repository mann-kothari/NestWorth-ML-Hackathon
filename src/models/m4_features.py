
"""
NestWorth - M4 Feature Engineering
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class M4FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        bhk = X["bhk"].replace(0, np.nan)
        bathrooms = X["bathrooms"].replace(0, np.nan)
        total_floors = X["total_floors"].replace(0, np.nan)

        X["area_per_bhk"] = (
            X["area_sqft"] / bhk
        )

        X["area_per_bathroom"] = (
            X["area_sqft"] / bathrooms
        )

        X["floor_ratio"] = (
            X["floor"] / total_floors
        )

        X["bathrooms_per_bhk"] = (
            X["bathrooms"] / bhk
        )

        X["is_top_floor"] = (
            X["floor"] == X["total_floors"]
        ).astype(int)

        X["is_ground_floor"] = (
            X["floor"] == 0
        ).astype(int)

        X["parking_per_bhk"] = (
            X["parking_slots"] / bhk
        )

        X["metro_proximity"] = (
            1 / (1 + X["metro_km"])
        )

        X["school_rating_missing"] = (
            X["school_rating"].isna().astype(int)
        )

        X["month_sin"] = np.sin(
            2 * np.pi * X["listing_month"] / 12
        )

        X["month_cos"] = np.cos(
            2 * np.pi * X["listing_month"] / 12
        )

        return X.replace(
            [np.inf, -np.inf], np.nan
        )
