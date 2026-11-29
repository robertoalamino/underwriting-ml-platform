import numpy as np
import pandas as pd
import pytest

from underwriting.inference import predict_default_probability
from underwriting.schema import InputSchema, validate_input
from underwriting.training import train_logistic_regression

@pytest.fixture
def schema():
    """Return a structural schema for testing."""
    return InputSchema(
        numerical_features=("income",),
        categorical_features=("grade",),
    )


@pytest.fixture
def applicants():
    """Return valid applicant data for testing."""
    return pd.DataFrame({
        "income": [35000.0, 45000.0],
        "grade": ["A", "B"],
    })


def test_valid_input(schema, applicants):
    assert validate_input(applicants, schema) is None


def test_validation_does_not_modify_input(schema, applicants):
    original = applicants.copy(deep=True)

    validate_input(applicants, schema)

    pd.testing.assert_frame_equal(applicants, original)

def test_invalid_applicant_type(schema):
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_input({"income": 35000, "grade": "A"}, schema)


def test_invalid_schema_type(applicants):
    with pytest.raises(TypeError, match="InputSchema"):
        validate_input(applicants, None)


def test_empty_applicants(schema, applicants):
    empty = applicants.iloc[:0]

    with pytest.raises(ValueError, match="at least one row"):
        validate_input(empty, schema)


def test_duplicate_columns(schema, applicants):
    duplicated = pd.concat(
        [applicants, applicants[["income"]]],
        axis=1,
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        validate_input(duplicated, schema)


@pytest.mark.parametrize("feature", ["income", "grade"])
def test_missing_required_feature(schema, applicants, feature):
    incomplete = applicants.drop(columns=[feature])

    with pytest.raises(ValueError, match="Missing required features"):
        validate_input(incomplete, schema)


def test_extra_columns(schema, applicants):
    applicants["age"] = [30, 45]

    assert validate_input(applicants, schema) is None


def test_reordered_columns(schema, applicants):
    reordered = applicants[["grade", "income"]]

    assert validate_input(reordered, schema) is None

def test_non_string_column_names(schema, applicants):
    applicants[42] = [30, 45]

    with pytest.raises(TypeError, match="column names must be strings"):
        validate_input(applicants, schema)

def test_hierarchical_column_names(schema, applicants):
    applicants.columns = pd.MultiIndex.from_tuples([
        ("income", "value"),
        ("grade", "value"),
    ])

    with pytest.raises(TypeError, match="column names must be strings"):
        validate_input(applicants, schema)

@pytest.mark.parametrize("values", [
    pd.Series([35000, 45000]),
    pd.Series([35000.5, 45000.2]),
    pd.Series([35000.0, np.nan]),
    pd.Series([np.nan, np.nan]),
    pd.Series([35000, pd.NA], dtype="Int64"),
    pd.Series([35000.5, pd.NA], dtype="Float64"),
    pd.Series([pd.NA, pd.NA], dtype="Float64"),
])
def test_valid_numerical_values(schema, applicants, values):
    applicants["income"] = values

    assert validate_input(applicants, schema) is None


@pytest.mark.parametrize("values", [
    pd.Series(["35000", "45000"]),
    pd.Series([35000, "unknown"]),
    pd.Series([True, False]),
    pd.Series([1 + 2j, 3 + 4j]),
    pd.Series([None, None], dtype="object"),
    pd.Series([pd.NA, pd.NA], dtype="object"),
])
def test_invalid_numerical_types(schema, applicants, values):
    applicants["income"] = values

    with pytest.raises(TypeError, match="real numerical data type"):
        validate_input(applicants, schema)

@pytest.mark.parametrize("values", [
    pd.Series([35000.0, np.inf]),
    pd.Series([35000.0, -np.inf]),
    pd.Series([np.inf, pd.NA], dtype="Float64"),
])
def test_infinite_numerical_values(schema, applicants, values):
    applicants["income"] = values

    with pytest.raises(ValueError, match="contains infinite values"):
        validate_input(applicants, schema)

@pytest.mark.parametrize("values", [
    pd.Series(["A", "B"]),
    pd.Series(["B", "Z"]),
    pd.Series(["A", "B"], dtype="object"),
    pd.Series(["A", "B"], dtype="string"),
    pd.Series(["A", np.nan]),
    pd.Series(["A", np.nan], dtype="object"),
    pd.Series(["A", np.nan], dtype="category"),
    pd.Series([np.nan, np.nan]),
])
def test_valid_categorical_values(schema, applicants, values):
    applicants["grade"] = values

    assert validate_input(applicants, schema) is None


@pytest.mark.parametrize("values", [
    pd.Series([1, 2]),
    pd.Series([1.5, 2.5]),
    pd.Series(["A", 2]),
    pd.Series([True, False]),
    pd.Series([1, 2], dtype="category"),
])
def test_invalid_categorical_values(schema, applicants, values):
    applicants["grade"] = values

    with pytest.raises(TypeError, match="must contain string values"):
        validate_input(applicants, schema)

@pytest.mark.parametrize("values", [
    pd.Series(["A", None], dtype="object"),
    pd.Series(["A", pd.NA], dtype="object"),
    pd.Series(["A", pd.NA], dtype="string"),
    pd.Series([None, None], dtype="object"),
    pd.Series([pd.NA, pd.NA], dtype="string"),
])

def test_invalid_categorical_missing_values(
    schema, applicants, values
):
    applicants["grade"] = values

    with pytest.raises(
        ValueError,
        match="unsupported missing-value representations",
    ):
        validate_input(applicants, schema)

@pytest.fixture
def fitted_pipeline():
    """Return a fitted pipeline for integration testing."""

    X_train = pd.DataFrame({
        "income": [
            25000.0, 35000.0, 45000.0,
            55000.0, 65000.0, 75000.0,
        ],
        "loan_amount": [
            5000.0, 10000.0, 15000.0,
            20000.0, 25000.0, 30000.0,
        ],
        "grade": ["A", "A", "B", "B", "C", "C"],
        "purpose": [
            "car", "car", "house",
            "house", "car", "house",
        ],
    })

    y_train = pd.Series([0, 0, 0, 1, 1, 1])

    return train_logistic_regression(
        X_train=X_train,
        y_train=y_train,
        numerical_features=["income", "loan_amount"],
        categorical_features=["grade", "purpose"],
    )

def test_validation_and_prediction(fitted_pipeline):

    applicants = pd.DataFrame({
        "income": [35000.0, np.nan, 55000.0],
        "loan_amount": [10000.0, 15000.0, np.nan],
        "grade": ["A", np.nan, "Z"],
        "purpose": ["car", "house", np.nan],
    })

    probabilities = predict_default_probability(
        fitted_pipeline,
        applicants,
    )

    assert probabilities.shape == (3,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

def test_equivalent_input_representations(fitted_pipeline):

    reference = pd.DataFrame({
        "income": [35000.0, np.nan],
        "loan_amount": [10000.0, 15000.0],
        "grade": ["A", np.nan],
        "purpose": ["car", "house"],
    })

    alternative = pd.DataFrame({
        "income": pd.Series(
            [35000, pd.NA], dtype="Int64"
        ),
        "loan_amount": pd.Series(
            [10000, 15000], dtype="int64"
        ),
        "grade": pd.Series(
            ["A", np.nan], dtype="category"
        ),
        "purpose": pd.Series(
            ["car", "house"], dtype="object"
        ),
    })

    reference_probabilities = predict_default_probability(
        fitted_pipeline,
        reference,
    )

    alternative_probabilities = predict_default_probability(
        fitted_pipeline,
        alternative,
    )

    np.testing.assert_allclose(
        reference_probabilities,
        alternative_probabilities,
        rtol=1e-12,
        atol=1e-12,
    )

@pytest.mark.parametrize("modification", [
    "reordered",
    "extra_columns",
    "both",
])
def test_structural_prediction_invariance(
    fitted_pipeline, modification
):

    reference = pd.DataFrame({
        "income": [35000.0, 45000.0],
        "loan_amount": [10000.0, 15000.0],
        "grade": ["A", "B"],
        "purpose": ["car", "house"],
    })

    alternative = reference.copy(deep=True)

    if modification in ("extra_columns", "both"):
        alternative["age"] = [30, 45]
        alternative["identifier"] = ["X001", "X002"]

    if modification in ("reordered", "both"):
        alternative = alternative[
            list(reversed(alternative.columns))
        ]

    reference_probabilities = predict_default_probability(
        fitted_pipeline,
        reference,
    )

    alternative_probabilities = predict_default_probability(
        fitted_pipeline,
        alternative,
    )

    np.testing.assert_allclose(
        reference_probabilities,
        alternative_probabilities,
        rtol=1e-12,
        atol=1e-12,
    )