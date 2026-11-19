from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline


def load_model(model_path: str | Path) -> Pipeline:
    """Load a previously fitted underwriting pipeline."""

    pipeline = joblib.load(model_path)

    if not isinstance(pipeline, Pipeline):
        raise TypeError("The saved model is not a scikit-learn Pipeline.")

    return pipeline


def predict_default_probability(
    pipeline: Pipeline,
    applicants: pd.DataFrame,
) -> np.ndarray:
    """Predict default probabilities for one or more applicants."""

    classes = pipeline.classes_

    if 1 not in classes:
        raise ValueError("The model does not contain default class 1.")

    default_index = np.flatnonzero(classes == 1)[0]

    probabilities = pipeline.predict_proba(applicants)

    return probabilities[:, default_index]