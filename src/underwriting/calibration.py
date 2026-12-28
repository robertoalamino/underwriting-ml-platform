import math
import numpy as np

from dataclasses import dataclass
from numbers import Real
from scipy.special import expit


@dataclass(frozen=True)
class LogisticCalibrator:
    """Represent a fitted logistic probability calibrator."""

    intercept: float
    slope: float = 1.0
    epsilon: float = 1e-10

    def __post_init__(self) -> None:
        """Validate and normalise calibration parameters."""

        for name in ("intercept", "slope", "epsilon"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")

            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} must be finite.") from exc

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

            object.__setattr__(self, name, value)

        if self.slope <= 0:
            raise ValueError("The calibration slope must be positive.")

        if not 0 < self.epsilon < 0.5:
            raise ValueError("epsilon must lie strictly between 0 and 0.5.")

        if 1.0 - self.epsilon == 1.0:
            raise ValueError(
                "epsilon is too small for floating-point clipping."
            )

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        """Apply the fitted logistic probability calibration."""

        logits = _probabilities_to_logits(
            probabilities,
            epsilon=self.epsilon,
        )

        try:
            with np.errstate(
                over="raise",
                invalid="raise",
                under="ignore",
            ):
                calibrated_logits = (
                    self.intercept + self.slope * logits
                )

        except FloatingPointError as exc:
            raise ValueError(
                "The calibration produced non-representable logits."
            ) from exc

        return expit(calibrated_logits)

def _probabilities_to_logits(
    probabilities: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Convert probabilities to numerically stable clipped logits.

    The clipping threshold must have been validated by the caller.
    """

    if not isinstance(probabilities, np.ndarray):
        raise TypeError("Probabilities must be a NumPy array.")

    if np.ma.isMaskedArray(probabilities):
        raise TypeError("Masked probability arrays are not supported.")

    if probabilities.ndim != 1:
        raise ValueError("Probabilities must be one-dimensional.")

    if probabilities.size == 0:
        raise ValueError("Probabilities must not be empty.")

    if probabilities.dtype.kind not in "iuf":
        raise TypeError("Probabilities must have a real numerical data type.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must be finite.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must lie between 0 and 1.")

    probabilities = probabilities.astype(np.float64, copy=False)

    clipped = np.clip(
        probabilities,
        epsilon,
        1.0 - epsilon,
    )

    return np.log(clipped) - np.log1p(-clipped)
