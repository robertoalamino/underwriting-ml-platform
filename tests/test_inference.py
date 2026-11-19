import joblib
import numpy as np
import pandas as pd
import pytest

from underwriting.training import train_logistic_regression
from underwriting.inference import (
    load_model,
    predict_default_probability,
)


def test_inference(tmp_path):
    """Test inference using a saved and reloaded model."""

    # Create a small synthetic classification dataset.
    X = pd.DataFrame({
        "income": [1000.0, 2000.0, np.nan, 4000.0, 5000.0, 6000.0],
        "grade": ["A", "B", "A", "B", "A", "B"],
    })

    y = np.array([0, 0, 0, 1, 1, 1])

    # Train a model using the reusable training function.
    pipeline = train_logistic_regression(
        X_train=X,
        y_train=y,
        numerical_features=["income"],
        categorical_features=["grade"],
    )

    # Save the fitted model.
    model_path = tmp_path / "test_model.joblib"
    joblib.dump(pipeline, model_path)

    # Load the model through the inference module.
    loaded_pipeline = load_model(model_path)

    # Predict default probabilities for new applicants.
    new_applicants = pd.DataFrame({
        "income": [1500.0, 4500.0],
        "grade": ["A", "B"],
    })

    probabilities = predict_default_probability(
        loaded_pipeline,
        new_applicants,
    )

    # Verify the output structure and probability values.
    assert probabilities.shape == (2,)
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities >= 0) & (probabilities <= 1))

    # Verify consistency with direct scikit-learn predictions.
    expected = pipeline.predict_proba(new_applicants)[:, 1]

    np.testing.assert_array_equal(probabilities, expected)

def test_default_probability_class_order():
    """Ensure default probability uses class 1, regardless of ordering."""

    class MockPipeline:
        classes_ = np.array([1, 0])

        def predict_proba(self, applicants):
            return np.array([[0.8, 0.2], [0.3, 0.7]])

    applicants = pd.DataFrame({"income": [1000.0, 2000.0]})

    probabilities = predict_default_probability(
        MockPipeline(),
        applicants,
    )

    np.testing.assert_array_equal(
        probabilities,
        np.array([0.8, 0.3]),
    )

def test_missing_default_class():
    """Reject models that do not contain default class 1."""

    class MockPipeline:
        classes_ = np.array([0, 2])

        def predict_proba(self, applicants):
            return np.array([[0.7, 0.3]])

    applicants = pd.DataFrame({"income": [1000.0]})

    with pytest.raises(
        ValueError,
        match="The model does not contain default class 1",
    ):
        predict_default_probability(MockPipeline(), applicants)