from dataclasses import FrozenInstanceError

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from underwriting.preprocessing import build_preprocessor
from underwriting.schema import InputSchema, extract_input_schema
from underwriting.training import train_logistic_regression


def test_valid_schema():
    schema = InputSchema(
        numerical_features=("income", "age"),
        categorical_features=("grade",),
    )

    assert schema.numerical_features == ("income", "age")
    assert schema.categorical_features == ("grade",)
    assert schema.required_features == ("income", "age", "grade")

def test_empty_schema():
    with pytest.raises(
        ValueError,
        match="The schema must contain at least one feature.",
    ):
        InputSchema(
            numerical_features=(),
            categorical_features=(),
        )

@pytest.mark.parametrize(
    "numerical_features, categorical_features",
    [
        (("income", "income"), ("grade",)),
        (("income",), ("grade", "grade")),
        (("income", "grade"), ("grade",)),
    ],
)
def test_duplicate_features(
    numerical_features,
    categorical_features,
):
    with pytest.raises(
        ValueError,
        match="The schema contains duplicate feature names.",
    ):
        InputSchema(
            numerical_features=numerical_features,
            categorical_features=categorical_features,
        )

@pytest.mark.parametrize(
    "numerical_features, categorical_features",
    [
        (["income"], ("grade",)),
        (("income",), ["grade"]),
        ("income", ("grade",)),
        (("income",), None),
    ],
)
def test_invalid_feature_collections(
    numerical_features,
    categorical_features,
):
    with pytest.raises(
        TypeError,
        match="Feature collections must be tuples.",
    ):
        InputSchema(
            numerical_features=numerical_features,
            categorical_features=categorical_features,
        )

@pytest.mark.parametrize(
    "numerical_features, categorical_features",
    [
        (("income", 123), ("grade",)),
        (("income",), ("grade", 123)),
    ],
)
def test_invalid_feature_names(
    numerical_features,
    categorical_features,
):
    with pytest.raises(
        TypeError,
        match="Feature names must be strings.",
    ):
        InputSchema(
            numerical_features=numerical_features,
            categorical_features=categorical_features,
        )

def test_schema_immutability():
    schema = InputSchema(
        numerical_features=("income",),
        categorical_features=("grade",),
    )

    with pytest.raises(FrozenInstanceError):
        schema.numerical_features = ("age",)

@pytest.mark.parametrize(
    "numerical_features, categorical_features, expected_features",
    [
        (("income", "age"), (), ("income", "age")),
        ((), ("grade", "purpose"), ("grade", "purpose")),
    ],
)

def test_single_group_schema(
    numerical_features,
    categorical_features,
    expected_features,
):
    schema = InputSchema(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )

    assert schema.required_features == expected_features

def test_extract_input_schema():
    X = pd.DataFrame({
        "income": [25000, 35000, 45000, 55000, 65000, 75000],
        "age": [25, 30, 35, 40, 45, 50],
        "grade": ["A", "B", "A", "B", "C", "C"],
    })

    y = pd.Series([0, 0, 0, 1, 1, 1])

    pipeline = train_logistic_regression(
        X_train=X,
        y_train=y,
        numerical_features=["income", "age"],
        categorical_features=["grade"],
    )

    schema = extract_input_schema(pipeline)

    assert isinstance(schema, InputSchema)
    assert schema.numerical_features == ("income", "age")
    assert schema.categorical_features == ("grade",)
    assert schema.required_features == ("income", "age", "grade")

def test_invalid_pipeline_type():
    with pytest.raises(
        TypeError,
        match="Expected a scikit-learn Pipeline.",
    ):
        extract_input_schema(None)


def test_missing_preprocessor():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
    ])

    with pytest.raises(
        ValueError,
        match="The pipeline does not contain a preprocessor.",
    ):
        extract_input_schema(pipeline)


def test_invalid_preprocessor_type():
    pipeline = Pipeline([
        ("preprocessor", StandardScaler()),
    ])

    with pytest.raises(
        TypeError,
        match="Expected a ColumnTransformer preprocessor.",
    ):
        extract_input_schema(pipeline)


def test_unfitted_preprocessor():
    preprocessor = build_preprocessor(
        numerical_features=["income"],
        categorical_features=["grade"],
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    with pytest.raises(NotFittedError):
        extract_input_schema(pipeline)

def test_missing_transformer():
    X = pd.DataFrame({
        "income": [25000, 35000, 45000],
    })

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), ["income"]),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    pipeline.fit(X)

    with pytest.raises(
        ValueError,
        match="Missing transformers",
    ):
        extract_input_schema(pipeline)

def test_unexpected_transformer():
    X = pd.DataFrame({
        "income": [25000, 35000, 45000],
        "age": [25, 30, 35],
        "grade": ["A", "B", "C"],
    })

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), ["income"]),
        ("cat", "passthrough", ["grade"]),
        ("custom", StandardScaler(), ["age"]),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    pipeline.fit(X)

    with pytest.raises(
        ValueError,
        match="Unexpected transformers",
    ):
        extract_input_schema(pipeline)

def test_invalid_remainder():
    X = pd.DataFrame({
        "income": [25000, 35000, 45000],
        "grade": ["A", "B", "C"],
        "age": [25, 30, 35],
    })

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["income"]),
            ("cat", "passthrough", ["grade"]),
        ],
        remainder="passthrough",
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    pipeline.fit(X)

    with pytest.raises(
        ValueError,
        match="The preprocessor must discard unassigned columns.",
    ):
        extract_input_schema(pipeline)

@pytest.mark.parametrize("dropped_group", ["num", "cat"])
def test_dropped_transformer(dropped_group):
    X = pd.DataFrame({
        "income": [25000, 35000, 45000],
        "grade": ["A", "B", "C"],
    })

    numerical_transformer = (
        "drop" if dropped_group == "num" else StandardScaler()
    )

    categorical_transformer = (
        "drop" if dropped_group == "cat" else "passthrough"
    )

    preprocessor = ColumnTransformer([
        ("num", numerical_transformer, ["income"]),
        ("cat", categorical_transformer, ["grade"]),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    pipeline.fit(X)

    with pytest.raises(
        ValueError,
        match=f"Transformer '{dropped_group}' must be a preprocessing estimator.",
    ):
        extract_input_schema(pipeline)

@pytest.mark.parametrize(
    "selector, expected_message",
    [
        (
            slice(0, 1),
            "Unsupported column selector",
        ),
        (
            [0],
            "must select columns by name",
        ),
        (
            [True, False],
            "must select columns by name",
        ),
    ],
)
def test_unsupported_column_selector(
    selector,
    expected_message,
):
    X = pd.DataFrame({
        "income": [25000, 35000, 45000],
        "grade": ["A", "B", "C"],
    })

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), selector),
        ("cat", "passthrough", ["grade"]),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    pipeline.fit(X)

    with pytest.raises(
        TypeError,
        match=expected_message,
    ):
        extract_input_schema(pipeline)

@pytest.mark.parametrize(
    "numerical_features, categorical_features",
    [
        (["income"], []),
        ([], ["grade"]),
    ],
)
def test_extract_single_group_schema(
    numerical_features,
    categorical_features,
):
    X = pd.DataFrame({
        "income": [25000, 35000, 45000],
        "grade": ["A", "B", "C"],
    })

    preprocessor = build_preprocessor(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    pipeline.fit(X)

    schema = extract_input_schema(pipeline)

    assert schema.numerical_features == tuple(numerical_features)
    assert schema.categorical_features == tuple(categorical_features)

def test_extract_schema_with_discarded_columns():
    X = pd.DataFrame({
        "income": [25000, 35000, 45000],
        "grade": ["A", "B", "C"],
        "age": [25, 30, 35],
    })

    preprocessor = build_preprocessor(
        numerical_features=["income"],
        categorical_features=["grade"],
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
    ])

    pipeline.fit(X)

    schema = extract_input_schema(pipeline)

    assert schema.numerical_features == ("income",)
    assert schema.categorical_features == ("grade",)
    assert schema.required_features == ("income", "grade")
    assert "age" not in schema.required_features