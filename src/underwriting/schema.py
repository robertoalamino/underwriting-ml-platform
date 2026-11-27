from dataclasses import dataclass
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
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
