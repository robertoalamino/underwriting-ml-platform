import math
import numpy as np

from dataclasses import dataclass
from numbers import Real
from scipy.optimize import brentq, minimize
from scipy.special import expit

def _normalise_real_parameter(
    value: Real,
    name: str,
) -> float:
    """Validate and normalise a finite real parameter."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")

    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite.") from exc

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return value


def _validate_epsilon(epsilon: float) -> float:
    """Validate the probability clipping threshold."""

    epsilon = _normalise_real_parameter(epsilon, "epsilon")

    if not 0 < epsilon < 0.5:
        raise ValueError(
            "epsilon must lie strictly between 0 and 0.5."
        )

    if 1.0 - epsilon == 1.0:
        raise ValueError(
            "epsilon is too small for floating-point clipping."
        )

    return epsilon

@dataclass(frozen=True)
class LogisticCalibrator:
    """Represent a fitted logistic probability calibrator."""

    intercept: float
    slope: float = 1.0
    epsilon: float = 1e-10

    def __post_init__(self) -> None:
        """Validate and normalise calibration parameters."""

        for name in ("intercept", "slope"):
            value = _normalise_real_parameter(
                getattr(self, name),
                name,
            )

            object.__setattr__(self, name, value)

        if self.slope <= 0:
            raise ValueError(
                "The calibration slope must be positive."
            )

        epsilon = _validate_epsilon(self.epsilon)

        object.__setattr__(self, "epsilon", epsilon)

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

def _validate_calibration_outcomes(
    outcomes: np.ndarray,
    expected_size: int,
) -> np.ndarray:
    """Validate binary outcomes for calibration parameter estimation."""

    if not isinstance(outcomes, np.ndarray):
        raise TypeError("Outcomes must be a NumPy array.")

    if np.ma.isMaskedArray(outcomes):
        raise TypeError("Masked outcome arrays are not supported.")

    if outcomes.ndim != 1:
        raise ValueError("Outcomes must be one-dimensional.")

    if outcomes.size != expected_size:
        raise ValueError(
            "Probabilities and outcomes must have the same length."
        )

    if outcomes.dtype.kind not in "biuf":
        raise TypeError(
            "Outcomes must have a real numerical or boolean data type."
        )

    if not np.all(np.isfinite(outcomes)):
        raise ValueError("Outcomes must be finite.")

    if not np.all((outcomes == 0) | (outcomes == 1)):
        raise ValueError("Outcomes must contain only zero and one.")

    if not (np.any(outcomes == 0) and np.any(outcomes == 1)):
        raise ValueError(
            "Calibration outcomes must contain both classes."
        )

    return outcomes.astype(np.float64, copy=False)

def _prepare_calibration_data(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Prepare validated logits and outcomes for calibration fitting."""

    epsilon = _validate_epsilon(epsilon)

    logits = _probabilities_to_logits(
        probabilities,
        epsilon=epsilon,
    )

    outcomes = _validate_calibration_outcomes(
        outcomes,
        expected_size=logits.size,
    )

    return logits, outcomes, epsilon

def fit_intercept_calibration(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    *,
    epsilon: float = 1e-10,
) -> LogisticCalibrator:
    """Fit an intercept-only logistic probability calibrator."""

    logits, outcomes, epsilon = _prepare_calibration_data(
        probabilities,
        outcomes,
        epsilon,
    )

    n_positive = np.count_nonzero(outcomes)
    n_negative = outcomes.size - n_positive

    prevalence_logit = (
        math.log(n_positive) - math.log(n_negative)
    )

    lower = prevalence_logit - float(np.max(logits)) - 1.0
    upper = prevalence_logit - float(np.min(logits)) + 1.0

    signed_outcomes = 1.0 - 2.0 * outcomes

    def gradient(intercept: float) -> float:
        shifted_logits = logits + intercept

        return float(
            np.mean(
                signed_outcomes
                * expit(signed_outcomes * shifted_logits)
            )
        )

    intercept, result = brentq(
        gradient,
        lower,
        upper,
        xtol=1e-12,
        full_output=True,
        disp=False,
    )

    if not result.converged or not math.isfinite(intercept):
        raise RuntimeError(
            "Intercept calibration failed to converge."
        )

    return LogisticCalibrator(
        intercept=intercept,
        slope=1.0,
        epsilon=epsilon,
    )

def _validate_logistic_calibration_identifiability(
    logits: np.ndarray,
    outcomes: np.ndarray,
) -> None:
    """Verify that a finite positive-slope calibration is identifiable."""

    if np.min(logits) == np.max(logits):
        raise ValueError(
            "Full logistic calibration requires non-constant logits."
        )

    negative_logits = logits[outcomes == 0]
    positive_logits = logits[outcomes == 1]

    if (
        np.max(negative_logits) <= np.min(positive_logits)
        or np.max(positive_logits) <= np.min(negative_logits)
    ):
        raise ValueError(
            "Complete or quasi-complete separation prevents "
            "finite logistic calibration parameter estimation."
        )

    reference = logits[0]

    mean_negative = np.mean(negative_logits - reference)
    mean_positive = np.mean(positive_logits - reference)

    if mean_positive <= mean_negative:
        raise ValueError(
            "The optimal calibration slope is not strictly positive."
        )

def _standardise_calibration_logits(
    logits: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Standardise validated logits for calibration optimisation."""

    reference = float(logits[0])

    centre = reference + float(
        np.mean(logits - reference)
    )

    centred = logits - centre

    magnitude = float(np.max(np.abs(centred)))

    if magnitude == 0.0:
        raise ValueError(
            "Cannot standardise constant logits."
        )

    scaled = centred / magnitude

    scale = magnitude * math.sqrt(
        float(np.mean(scaled ** 2))
    )

    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            "Cannot compute a finite positive logit scale."
        )

    standardised = centred / scale

    return standardised, centre, scale

def _logistic_calibration_objective(
    parameters: np.ndarray,
    standardised_logits: np.ndarray,
    signed_outcomes: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Evaluate the stable logistic loss and its gradient."""

    intercept, slope = parameters

    logits = intercept + slope * standardised_logits

    signed_logits = signed_outcomes * logits

    loss = float(
        np.mean(np.logaddexp(0.0, signed_logits))
    )

    residuals = signed_outcomes * expit(signed_logits)

    gradient = np.array(
        [
            np.mean(residuals),
            np.mean(residuals * standardised_logits),
        ],
        dtype=np.float64,
    )

    return loss, gradient

def _logistic_calibration_hessian(
    parameters: np.ndarray,
    standardised_logits: np.ndarray,
) -> np.ndarray:
    """Evaluate the numerically stable calibration Hessian."""

    intercept, slope = parameters

    logits = intercept + slope * standardised_logits

    weights = expit(logits) * expit(-logits)

    h00 = np.mean(weights)

    h01 = np.mean(
        weights * standardised_logits
    )

    h11 = np.mean(
        weights * standardised_logits ** 2
    )

    return np.array(
        [
            [h00, h01],
            [h01, h11],
        ],
        dtype=np.float64,
    )

def fit_logistic_calibration(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    *,
    epsilon: float = 1e-10,
) -> LogisticCalibrator:
    """Fit an intercept and slope logistic probability calibrator."""

    logits, outcomes, epsilon = _prepare_calibration_data(
        probabilities,
        outcomes,
        epsilon,
    )

    _validate_logistic_calibration_identifiability(
        logits,
        outcomes,
    )

    standardised_logits, centre, scale = (
        _standardise_calibration_logits(logits)
    )

    signed_outcomes = 1.0 - 2.0 * outcomes

    n_positive = np.count_nonzero(outcomes)
    n_negative = outcomes.size - n_positive

    initial_parameters = np.array(
        [
            math.log(n_positive) - math.log(n_negative),
            0.0,
        ],
        dtype=np.float64,
    )

    def objective(parameters: np.ndarray):
        return _logistic_calibration_objective(
            parameters,
            standardised_logits,
            signed_outcomes,
        )

    def hessian(parameters: np.ndarray):
        return _logistic_calibration_hessian(
            parameters,
            standardised_logits,
        )

    gradient_tolerance = 1e-8

    result = minimize(
        objective,
        initial_parameters,
        method="trust-exact",
        jac=True,
        hess=hessian,
        options={
            "gtol": gradient_tolerance,
            "maxiter": 1000,
        },
    )

    if not result.success:
        raise RuntimeError(
            f"Full logistic calibration failed to converge: "
            f"{result.message}"
        )

    if not np.all(np.isfinite(result.x)):
        raise RuntimeError(
            "Calibration produced non-finite parameters."
        )

    loss, gradient = objective(result.x)

    if (
        not math.isfinite(loss)
        or not np.all(np.isfinite(gradient))
        or np.linalg.norm(gradient) > gradient_tolerance
    ):
        raise RuntimeError(
            "Calibration failed the optimality check."
        )

    curvature = hessian(result.x)

    if (
        not np.all(np.isfinite(curvature))
        or np.any(np.linalg.eigvalsh(curvature) <= 0.0)
    ):
        raise RuntimeError(
            "Calibration produced a numerically singular "
            "or indefinite Hessian."
        )

    alpha, beta = map(float, result.x)

    slope = beta / scale
    intercept = alpha - slope * centre

    if not math.isfinite(intercept) or not math.isfinite(slope):
        raise RuntimeError(
            "Calibration produced non-representable coefficients."
        )

    if slope <= 0.0:
        raise RuntimeError(
            "Calibration produced a non-positive slope."
        )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            fitted_logits = alpha + beta * standardised_logits
            reconstructed_logits = intercept + slope * logits

    except FloatingPointError as exc:
        raise RuntimeError(
            "Calibration coefficient reconstruction failed."
        ) from exc

    if not np.allclose(
        fitted_logits,
        reconstructed_logits,
        rtol=1e-10,
        atol=1e-10,
    ):
        raise RuntimeError(
            "Calibration coefficient reconstruction "
            "lost numerical precision."
        )

    return LogisticCalibrator(
        intercept=intercept,
        slope=slope,
        epsilon=epsilon,
    )
