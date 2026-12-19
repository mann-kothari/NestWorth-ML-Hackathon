
"""
NestWorth ML Hackathon
M3 - Advanced Regression Feature Engineering
"""

import numpy as np

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)


class M3FeatureEngineer(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        # 1. Property size features

        X["log_area"] = np.log1p(
            X["area_sqft"].clip(lower=0)
        )

        X["area_squared"] = (
            X["area_sqft"] ** 2
        )

        X["area_per_bhk"] = (
            X["area_sqft"]
            / X["bhk"].clip(lower=1)
        )

        X["area_per_bathroom"] = (
            X["area_sqft"]
            / X["bathrooms"].clip(lower=1)
        )

        # 2. Floor-related features

        X["relative_floor"] = (
            X["floor"]
            / X["total_floors"].clip(lower=1)
        )

        X["is_top_floor"] = (
            X["floor"] == X["total_floors"]
        ).astype(int)

        X["is_ground_floor"] = (
            X["floor"] == 0
        ).astype(int)

        # 3. Property age features

        X["age_squared"] = (
            X["age_years"] ** 2
        )

        X["log_age"] = np.log1p(
            X["age_years"].clip(lower=0)
        )

        # 4. Accessibility features

        X["metro_proximity"] = (
            1 / (1 + X["metro_km"].clip(lower=0))
        )

        X["log_metro_distance"] = np.log1p(
            X["metro_km"].clip(lower=0)
        )

        # 5. Interaction features

        X["area_amenities"] = (
            X["area_sqft"]
            * X["amenities_score"]
        )

        X["area_school"] = (
            X["area_sqft"]
            * X["school_rating"]
        )

        X["area_age"] = (
            X["area_sqft"]
            * X["age_years"]
        )

        X["area_metro"] = (
            X["area_sqft"]
            * X["metro_km"]
        )

        X["bathroom_bhk_ratio"] = (
            X["bathrooms"]
            / X["bhk"].clip(lower=1)
        )

        # 6. Seasonal features

        X["month_sin"] = np.sin(
            2 * np.pi * X["listing_month"] / 12
        )

        X["month_cos"] = np.cos(
            2 * np.pi * X["listing_month"] / 12
        )

        return X
