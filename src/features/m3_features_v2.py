
"""
NestWorth ML Hackathon
M3 - Advanced Categorical Interaction Features
"""

import pandas as pd

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)

from src.features.m3_features import (
    M3FeatureEngineer
)


class M3FeatureEngineerV2(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):

        self.categories_ = {}

        categorical_columns = [
            "locality",
            "builder_grade",
            "furnishing",
            "facing"
        ]

        for column in categorical_columns:

            self.categories_[column] = (
                X[column]
                .dropna()
                .unique()
                .tolist()
            )

        return self

    def transform(self, X):

        X = M3FeatureEngineer().transform(X)

        new_features = {}

        # 1. Area interactions with categories

        for column, categories in (
            self.categories_.items()
        ):

            for index, category in enumerate(
                categories
            ):

                mask = (
                    X[column]
                    .eq(category)
                    .fillna(False)
                    .astype(float)
                )

                new_features[
                    f"area_x_{column}_{index}"
                ] = X["area_sqft"] * mask

        # 2. Age and locality interactions

        for index, locality in enumerate(
            self.categories_["locality"]
        ):

            mask = (
                X["locality"]
                .eq(locality)
                .fillna(False)
                .astype(float)
            )

            new_features[
                f"age_x_locality_{index}"
            ] = X["age_years"] * mask

        # 3. Additional numerical interactions

        new_features["area_x_metro_proximity"] = (
            X["area_sqft"]
            * X["metro_proximity"]
        )

        new_features["area_x_relative_floor"] = (
            X["area_sqft"]
            * X["relative_floor"]
        )

        new_features["area_x_parking"] = (
            X["area_sqft"]
            * X["parking_slots"]
        )

        new_features["area_x_bathrooms"] = (
            X["area_sqft"]
            * X["bathrooms"]
        )

        new_features["area_x_bhk"] = (
            X["area_sqft"]
            * X["bhk"]
        )

        interaction_df = pd.DataFrame(
            new_features,
            index=X.index
        )

        return pd.concat(
            [X, interaction_df],
            axis=1
        )
