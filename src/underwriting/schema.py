from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_float_dtype,
    is_integer_dtype,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

@dataclass(frozen=True)
class InputSchema:
    """Structural input schema for an underwriting model."""

    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the internal consistency of the schema."""

        for group in (
            self.numerical_features,
            self.categorical_features,
        ):
            if not isinstance(group, tuple):
                raise TypeError(
                    "Feature collections must be tuples."
                )

            if not all(isinstance(feature, str) for feature in group):
                raise TypeError(
                    "Feature names must be strings."
                )

        features = self.required_features

        if not features:
            raise ValueError(
                "The schema must contain at least one feature."
            )

        if len(features) != len(set(features)):
            raise ValueError(
                "The schema contains duplicate feature names."
            )

    @property
    def required_features(self) -> tuple[str, ...]:
        """Return all required input features."""
        return self.numerical_features + self.categorical_features

def extract_input_schema(pipeline: Pipeline) -> InputSchema:
    """Extract the structural input schema from a fitted pipeline."""

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected a scikit-learn Pipeline.")

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("The pipeline does not contain a preprocessor.")

    preprocessor = pipeline.named_steps["preprocessor"]

    if not isinstance(preprocessor, ColumnTransformer):
        raise TypeError("Expected a ColumnTransformer preprocessor.")

    check_is_fitted(preprocessor)

    transformer_names = {
        name for name, _, _ in preprocessor.transformers_
    }

    required_transformers = {"num", "cat"}
    allowed_transformers = {"num", "cat", "remainder"}

    missing_transformers = required_transformers - transformer_names
    unexpected_transformers = transformer_names - allowed_transformers

    if missing_transformers:
        raise ValueError(
            f"Missing transformers: {sorted(missing_transformers)}"
        )

    if unexpected_transformers:
        raise ValueError(
            f"Unexpected transformers: {sorted(unexpected_transformers)}"
        )

    if preprocessor.remainder != "drop":
        raise ValueError(
            "The preprocessor must discard unassigned columns."
        )

    numerical_features = ()
    categorical_features = ()

    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder":
            continue

        if isinstance(transformer, str):
            raise ValueError(
                f"Transformer '{name}' must be a preprocessing estimator."
            )

        if not isinstance(columns, (list, tuple)):
            raise TypeError(
                f"Unsupported column selector for transformer '{name}'."
            )

        if not all(isinstance(column, str) for column in columns):
            raise TypeError(
                f"Transformer '{name}' must select columns by name."
            )

        if name == "num":
            numerical_features = tuple(columns)
        elif name == "cat":
            categorical_features = tuple(columns)

    return InputSchema(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )

def validate_input(
    applicants: pd.DataFrame,
    schema: InputSchema,
) -> None:
    """Validate applicant data against the model's input schema."""

    if not isinstance(applicants, pd.DataFrame):
        raise TypeError("Applicant data must be a pandas DataFrame.")

    if not isinstance(schema, InputSchema):
        raise TypeError("Expected an InputSchema object.")

    if len(applicants) == 0:
        raise ValueError("Applicant data must contain at least one row.")

    if not applicants.columns.is_unique:
        raise ValueError("Applicant data contains duplicate column names.")

    if not all(
        isinstance(column, str)
        for column in applicants.columns
    ):
        raise TypeError(
            "Applicant column names must be strings."
        )

    missing_features = [
        feature
        for feature in schema.required_features
        if feature not in applicants.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    for feature in schema.numerical_features:
        column = applicants[feature]

        if not (
            is_integer_dtype(column.dtype)
            or is_float_dtype(column.dtype)
        ):
            raise TypeError(
                f"Numerical feature '{feature}' must have "
                f"a real numerical data type; received {column.dtype}."
            )

        if np.isinf(column.dropna()).any():
            raise ValueError(
                f"Numerical feature '{feature}' contains infinite values."
            )

    for feature in schema.categorical_features:
        column = applicants[feature]

        observed = column.dropna()

        if not all(isinstance(value, str) for value in observed):
            raise TypeError(
                f"Categorical feature '{feature}' must contain "
                "string values."
            )

        missing = column[column.isna()]

        if not all(
            isinstance(value, (float, np.floating))
            and np.isnan(value)
            for value in missing
        ):
            raise ValueError(
                f"Categorical feature '{feature}' contains "
                "unsupported missing-value representations. "
                "Use NaN instead of None or pandas NA."
            )
