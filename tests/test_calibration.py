from dataclasses import FrozenInstanceError

import math
import numpy as np
import pytest

from types import SimpleNamespace

from underwriting.calibration import (
    LogisticCalibrator,
    _probabilities_to_logits,
    _validate_calibration_outcomes,
    fit_intercept_calibration,
    _validate_logistic_calibration_identifiability,
    _standardise_calibration_logits,
    _logistic_calibration_objective,
    _logistic_calibration_hessian,
    fit_logistic_calibration,
)


def test_intercept_only_calibrator():
    """Verify the default intercept-only configuration."""

    calibrator = LogisticCalibrator(intercept=0.2866)

    assert calibrator.intercept == 0.2866
    assert calibrator.slope == 1.0
    assert calibrator.epsilon == 1e-10


def test_full_calibrator():
    """Verify parameter storage and numerical normalisation."""

    calibrator = LogisticCalibrator(
        intercept=np.float64(0.2522),
        slope=2,
        epsilon=1e-6,
    )

    assert calibrator.intercept == 0.2522
    assert calibrator.slope == 2.0
    assert calibrator.epsilon == 1e-6

    assert type(calibrator.intercept) is float
    assert type(calibrator.slope) is float
    assert type(calibrator.epsilon) is float

@pytest.mark.parametrize(
    "parameter",
    ["intercept", "slope", "epsilon"],
)
def test_calibrator_immutability(parameter):
    """Prevent modification of fitted calibration parameters."""

    calibrator = LogisticCalibrator(intercept=0.2866)

    with pytest.raises(FrozenInstanceError):
        setattr(calibrator, parameter, 0.5)

@pytest.mark.parametrize(
    "parameter",
    ["intercept", "slope", "epsilon"],
)
@pytest.mark.parametrize(
    "value",
    ["0.5", None, True, 1 + 2j],
)
def test_invalid_parameter_type(parameter, value):
    """Reject non-real calibration parameters."""

    parameters = {
        "intercept": 0.25,
        "slope": 1.0,
        "epsilon": 1e-10,
    }

    parameters[parameter] = value

    with pytest.raises(TypeError, match="must be a real number"):
        LogisticCalibrator(**parameters)

@pytest.mark.parametrize(
    "parameter",
    ["intercept", "slope", "epsilon"],
)
@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_parameter(parameter, value):
    """Reject non-finite calibration parameters."""

    parameters = {
        "intercept": 0.25,
        "slope": 1.0,
        "epsilon": 1e-10,
    }

    parameters[parameter] = value

    with pytest.raises(ValueError, match="must be finite"):
        LogisticCalibrator(**parameters)


def test_parameter_overflow():
    """Reject parameters exceeding floating-point representation."""

    with pytest.raises(ValueError, match="must be finite"):
        LogisticCalibrator(intercept=10**400)

@pytest.mark.parametrize("slope", [0.0, -1.0])
def test_non_positive_slope(slope):
    """Reject calibration slopes that do not preserve ranking."""

    with pytest.raises(ValueError, match="slope must be positive"):
        LogisticCalibrator(intercept=0.0, slope=slope)


@pytest.mark.parametrize("epsilon", [-0.1, 0.0, 0.5, 1.0])
def test_invalid_epsilon(epsilon):
    """Enforce the mathematical bounds on epsilon."""

    with pytest.raises(
        ValueError,
        match="epsilon must lie strictly between",
    ):
        LogisticCalibrator(intercept=0.0, epsilon=epsilon)


def test_numerically_invalid_epsilon():
    """Reject epsilon values that cannot protect the upper endpoint."""

    with pytest.raises(
        ValueError,
        match="epsilon is too small",
    ):
        LogisticCalibrator(intercept=0.0, epsilon=1e-20)

def test_known_logits():
    """Verify logits against known analytical values."""

    probabilities = np.array([0.1, 0.5, 0.9])

    expected = np.array([
        -math.log(9.0),
        0.0,
        math.log(9.0),
    ])

    actual = _probabilities_to_logits(
        probabilities,
        epsilon=1e-10,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )

@pytest.mark.parametrize("epsilon", [1e-10, 0.01])
def test_probability_clipping(epsilon):
    """Verify clipping at both probability boundaries."""

    upper = 1.0 - epsilon

    probabilities = np.array([
        0.0,
        epsilon / 2,
        epsilon,
        upper,
        1.0 - epsilon / 2,
        1.0,
    ])

    logits = _probabilities_to_logits(
        probabilities,
        epsilon=epsilon,
    )

    expected_lower = math.log(epsilon / (1.0 - epsilon))
    expected_upper = math.log(upper / (1.0 - upper))

    expected = np.array(
        [expected_lower] * 3 + [expected_upper] * 3
    )

    np.testing.assert_allclose(
        logits,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )

    assert logits[0] == logits[1] == logits[2]
    assert logits[3] == logits[4] == logits[5]

@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.int64, np.uint64],
)
def test_logit_dtype_normalisation(dtype):
    """Ensure clipping operates in double precision."""

    probabilities = np.array([0, 1], dtype=dtype)

    logits = _probabilities_to_logits(
        probabilities,
        epsilon=1e-10,
    )

    reference = _probabilities_to_logits(
        np.array([0.0, 1.0], dtype=np.float64),
        epsilon=1e-10,
    )

    assert logits.dtype == np.dtype("float64")
    assert np.all(np.isfinite(logits))

    np.testing.assert_array_equal(logits, reference)

def test_logit_does_not_modify_input():
    """Ensure the original probability array remains unchanged."""

    probabilities = np.array([0.8, 0.0, 0.25, 1.0])
    original = probabilities.copy()

    _probabilities_to_logits(
        probabilities,
        epsilon=1e-10,
    )

    np.testing.assert_array_equal(
        probabilities,
        original,
    )


def test_logit_monotonicity():
    """Verify non-decreasing logits after clipping."""

    epsilon = 1e-10

    probabilities = np.array([
        0.0,
        epsilon / 2,
        0.05,
        0.5,
        0.99,
        1.0 - epsilon / 2,
        1.0,
    ])

    logits = _probabilities_to_logits(
        probabilities,
        epsilon=epsilon,
    )

    assert logits.shape == probabilities.shape
    assert np.all(np.diff(logits) >= 0)
    assert np.all(np.diff(logits[2:5]) > 0)

@pytest.mark.parametrize(
    "probabilities",
    [[0.1, 0.2], (0.1, 0.2), 0.5],
)
def test_logit_rejects_non_array(probabilities):
    """Reject unsupported input containers."""

    with pytest.raises(TypeError, match="must be a NumPy array"):
        _probabilities_to_logits(
            probabilities,
            epsilon=1e-10,
        )


def test_logit_rejects_masked_array():
    """Reject masked probability values."""

    probabilities = np.ma.array(
        [0.1, 0.2],
        mask=[False, True],
    )

    with pytest.raises(TypeError, match="Masked"):
        _probabilities_to_logits(
            probabilities,
            epsilon=1e-10,
        )

@pytest.mark.parametrize(
    "probabilities",
    [
        np.array(0.5),
        np.array([[0.1, 0.2]]),
    ],
)

def test_logit_rejects_invalid_dimensions(probabilities):
    """Require a one-dimensional probability vector."""

    with pytest.raises(ValueError, match="one-dimensional"):
        _probabilities_to_logits(
            probabilities,
            epsilon=1e-10,
        )

def test_logit_rejects_empty_array():
    """Reject empty probability vectors."""

    with pytest.raises(ValueError, match="must not be empty"):
        _probabilities_to_logits(
            np.array([]),
            epsilon=1e-10,
        )

@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([True, False]),
        np.array([0.1 + 0.2j]),
        np.array([0.1], dtype=object),
        np.array(["0.1"]),
        np.array(["2026-01-01"], dtype="datetime64[D]"),
        np.array([1], dtype="timedelta64[D]"),
    ],
)
def test_logit_rejects_invalid_dtype(probabilities):
    """Reject non-real numerical data types."""

    with pytest.raises(TypeError, match="real numerical data type"):
        _probabilities_to_logits(
            probabilities,
            epsilon=1e-10,
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_logit_rejects_non_finite_values(value):
    """Reject non-finite probability values."""

    probabilities = np.array([0.5, value])

    with pytest.raises(ValueError, match="must be finite"):
        _probabilities_to_logits(
            probabilities,
            epsilon=1e-10,
        )


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_logit_rejects_out_of_range_values(value):
    """Reject invalid probabilities rather than clipping them."""

    probabilities = np.array([0.5, value])

    with pytest.raises(ValueError, match="must lie between"):
        _probabilities_to_logits(
            probabilities,
            epsilon=1e-10,
        )

@pytest.mark.parametrize("epsilon", [1e-10, 0.01])
def test_identity_calibration(epsilon):
    """Verify identity calibration subject to clipping."""

    calibrator = LogisticCalibrator(
        intercept=0.0,
        slope=1.0,
        epsilon=epsilon,
    )

    probabilities = np.array([
        0.0, 0.1, 0.5, 0.9, 1.0
    ])

    expected = np.clip(
        probabilities,
        epsilon,
        1.0 - epsilon,
    )

    actual = calibrator.transform(probabilities)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=1e-15,
    )

def test_intercept_only_transformation():
    """Verify calibration against an analytical odds correction."""

    calibrator = LogisticCalibrator(
        intercept=math.log(2.0),
    )

    probabilities = np.array([0.1, 0.2, 0.5, 0.9])

    expected = (
        2.0 * probabilities
        / (1.0 + probabilities)
    )

    actual = calibrator.transform(probabilities)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=1e-15,
    )

def test_full_calibration_transformation():
    """Verify joint intercept and slope correction analytically."""

    calibrator = LogisticCalibrator(
        intercept=math.log(2.0),
        slope=2.0,
    )

    probabilities = np.array([0.1, 0.2, 0.5, 0.9])

    expected = (
        2.0 * probabilities**2
        / (
            2.0 * probabilities**2
            + (1.0 - probabilities)**2
        )
    )

    actual = calibrator.transform(probabilities)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=1e-15,
    )

@pytest.mark.parametrize(
    "intercept, slope",
    [
        (0.2866, 1.0),
        (0.2522, 0.9752),
    ],
)
def test_calibration_monotonicity(intercept, slope):
    """Verify ranking preservation for positive slopes."""

    epsilon = 1e-10

    calibrator = LogisticCalibrator(
        intercept=intercept,
        slope=slope,
        epsilon=epsilon,
    )

    probabilities = np.array([
        0.0,
        epsilon / 2,
        0.1,
        0.5,
        0.9,
        1.0 - epsilon / 2,
        1.0,
    ])

    calibrated = calibrator.transform(probabilities)

    assert np.all(np.diff(calibrated) >= 0)
    assert np.all(np.diff(calibrated[2:5]) > 0)

    assert calibrated[0] == calibrated[1]
    assert calibrated[-2] == calibrated[-1]

def test_calibration_preserves_input_structure():
    """Preserve row correspondence without modifying input."""

    calibrator = LogisticCalibrator(
        intercept=0.2522,
        slope=0.9752,
    )

    probabilities = np.array([0.8, 0.1, 0.5, 0.1])
    original = probabilities.copy()

    probabilities.flags.writeable = False

    calibrated = calibrator.transform(probabilities)

    expected = np.array([
        calibrator.transform(np.array([p]))[0]
        for p in probabilities
    ])

    assert calibrated.shape == probabilities.shape
    assert calibrated.dtype == np.dtype("float64")
    assert np.all(np.isfinite(calibrated))
    assert np.all((calibrated >= 0) & (calibrated <= 1))

    np.testing.assert_allclose(calibrated, expected)
    np.testing.assert_array_equal(probabilities, original)

@pytest.mark.parametrize(
    "intercept, expected",
    [
        (-1000.0, 0.0),
        (1000.0, 1.0),
    ],
)
def test_calibration_saturation(intercept, expected):
    """Allow finite logits to produce saturated probabilities."""

    calibrator = LogisticCalibrator(
        intercept=intercept,
    )

    probabilities = np.array([0.1, 0.5, 0.9])

    calibrated = calibrator.transform(probabilities)

    assert np.all(np.isfinite(calibrated))
    assert np.all(calibrated == expected)

@pytest.mark.parametrize(
    "intercept, slope",
    [
        (0.0, 1e308),
        (1.7e308, 1e307),
    ],
)
def test_calibration_rejects_overflow(intercept, slope):
    """Reject overflow during the affine transformation."""

    calibrator = LogisticCalibrator(
        intercept=intercept,
        slope=slope,
    )

    probabilities = np.array([0.9])

    with pytest.raises(
        ValueError,
        match="non-representable logits",
    ):
        calibrator.transform(probabilities)

@pytest.mark.parametrize(
    "probabilities, exception",
    [
        ([0.1, 0.2], TypeError),
        (np.array([[0.1, 0.2]]), ValueError),
        (np.array([]), ValueError),
        (np.array([True, False]), TypeError),
        (np.array([0.5, np.nan]), ValueError),
        (np.array([0.5, 1.1]), ValueError),
    ],
)
def test_calibration_rejects_invalid_input(
    probabilities,
    exception,
):
    """Ensure the public calibration interface validates inputs."""

    calibrator = LogisticCalibrator(intercept=0.0)

    with pytest.raises(exception):
        calibrator.transform(probabilities)
@pytest.mark.parametrize(
    "dtype",
    [
        np.int64,
        np.uint8,
        np.float32,
        np.float64,
        np.bool_,
    ],
)
def test_calibration_outcome_normalisation(dtype):
    outcomes = np.array([0, 1, 1, 0], dtype=dtype)

    validated = _validate_calibration_outcomes(
        outcomes,
        expected_size=4,
    )

    assert validated.dtype == np.float64

    np.testing.assert_array_equal(
        validated,
        np.array([0.0, 1.0, 1.0, 0.0]),
    )

@pytest.mark.parametrize(
    "outcomes",
    [
        [0, 1],
        (0, 1),
        1,
    ],
)
def test_calibration_outcomes_reject_non_array(outcomes):
    with pytest.raises(TypeError, match="NumPy array"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=2,
        )


@pytest.mark.parametrize(
    "mask",
    [
        [False, True],
        [False, False],
    ],
)
def test_calibration_outcomes_reject_masked_array(mask):
    outcomes = np.ma.array([0, 1], mask=mask)

    with pytest.raises(TypeError, match="Masked outcome arrays"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=2,
        )

@pytest.mark.parametrize(
    "outcomes",
    [
        np.array(1),
        np.array([[0, 1, 1, 0]]),
        np.array([[0], [1], [1], [0]]),
    ],
)
def test_calibration_outcomes_reject_invalid_dimensions(outcomes):
    with pytest.raises(ValueError, match="one-dimensional"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=4,
        )

@pytest.mark.parametrize(
    "outcomes",
    [
        np.array([]),
        np.array([0, 1]),
        np.array([0, 1, 1, 0, 1]),
    ],
)
def test_calibration_outcomes_reject_incorrect_length(outcomes):
    with pytest.raises(ValueError, match="same length"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=4,
        )

@pytest.mark.parametrize(
    "outcomes",
    [
        np.array(["0", "1"]),
        np.array([0, 1], dtype=object),
        np.array([0 + 0j, 1 + 0j]),
        np.array(
            ["2026-01-01", "2026-01-02"],
            dtype="datetime64[D]",
        ),
    ],
)
def test_calibration_outcomes_reject_invalid_dtype(outcomes):
    with pytest.raises(TypeError, match="data type"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=2,
        )

@pytest.mark.parametrize(
    "invalid_outcome",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_calibration_outcomes_reject_nonfinite(invalid_outcome):
    outcomes = np.array([0, 1, invalid_outcome])

    with pytest.raises(ValueError, match="finite"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=3,
        )


@pytest.mark.parametrize(
    "invalid_outcome",
    [
        -1,
        2,
        0.5,
        1.00000001,
    ],
)
def test_calibration_outcomes_reject_nonbinary(invalid_outcome):
    outcomes = np.array([0, 1, invalid_outcome])

    with pytest.raises(ValueError, match="zero and one"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=3,
        )


@pytest.mark.parametrize("outcome", [0, 1])
def test_calibration_outcomes_reject_single_class(outcome):
    outcomes = np.full(4, outcome)

    with pytest.raises(ValueError, match="both classes"):
        _validate_calibration_outcomes(
            outcomes,
            expected_size=4,
        )

def test_calibration_outcome_validation_preserves_input():
    outcomes = np.array([1, 0, 1, 0], dtype=np.int64)
    original = outcomes.copy()

    outcomes.setflags(write=False)

    validated = _validate_calibration_outcomes(
        outcomes,
        expected_size=4,
    )

    np.testing.assert_array_equal(outcomes, original)
    np.testing.assert_array_equal(validated, original)

@pytest.mark.parametrize(
    "probability, outcomes, expected_intercept",
    [
        (0.2, [0, 0, 1, 1], math.log(4)),
        (0.8, [0, 0, 1, 1], -math.log(4)),
        (0.5, [0, 0, 0, 1], -math.log(3)),
        (0.5, [0, 1, 1, 1], math.log(3)),
        (0.5, [0, 0, 1, 1], 0.0),
    ],
)
def test_intercept_calibration_analytical_solution(
    probability,
    outcomes,
    expected_intercept,
):
    outcomes = np.array(outcomes)
    probabilities = np.full(outcomes.size, probability)

    calibrator = fit_intercept_calibration(
        probabilities,
        outcomes,
    )

    assert calibrator.intercept == pytest.approx(
        expected_intercept,
        abs=1e-10,
        rel=0,
    )

    assert calibrator.slope == 1.0

    np.testing.assert_allclose(
        calibrator.transform(probabilities),
        np.full(outcomes.size, outcomes.mean()),
        atol=1e-12,
        rtol=0,
    )

def test_intercept_calibration_heterogeneous_analytical_solution():
    probabilities = np.array([1 / 3, 1 / 5, 1 / 2, 1 / 3])
    outcomes = np.array([0, 0, 1, 1])

    calibrator = fit_intercept_calibration(
        probabilities,
        outcomes,
    )

    assert calibrator.intercept == pytest.approx(
        math.log(2),
        abs=1e-10,
        rel=0,
    )

    np.testing.assert_allclose(
        calibrator.transform(probabilities),
        np.array([1 / 2, 1 / 3, 2 / 3, 1 / 2]),
        atol=1e-12,
        rtol=0,
    )

@pytest.mark.parametrize(
    "probability, expected_intercept",
    [
        (0.0, math.log(7)),
        (1.0, -math.log(7)),
    ],
)
def test_intercept_calibration_clipped_endpoints(
    probability,
    expected_intercept,
):
    probabilities = np.full(4, probability)
    outcomes = np.array([0, 0, 1, 1])

    calibrator = fit_intercept_calibration(
        probabilities,
        outcomes,
        epsilon=0.125,
    )

    assert calibrator.epsilon == 0.125

    assert calibrator.intercept == pytest.approx(
        expected_intercept,
        abs=1e-10,
        rel=0,
    )

    np.testing.assert_allclose(
        calibrator.transform(probabilities),
        np.full(4, 0.5),
        atol=1e-12,
        rtol=0,
    )

@pytest.mark.parametrize("rare_outcome", [0, 1])
def test_intercept_calibration_severe_class_imbalance(
    rare_outcome,
):
    n = 10_000

    probabilities = np.full(n, 0.5)
    outcomes = np.full(n, 1 - rare_outcome)
    outcomes[0] = rare_outcome

    expected_intercept = (
        (1 - 2 * rare_outcome) * math.log(n - 1)
    )

    calibrator = fit_intercept_calibration(
        probabilities,
        outcomes,
    )

    assert calibrator.intercept == pytest.approx(
        expected_intercept,
        abs=1e-10,
        rel=0,
    )

    assert abs(calibrator.intercept) > 5.0

    assert calibrator.transform(
        probabilities
    ).mean() == pytest.approx(
        outcomes.mean(),
        abs=1e-12,
        rel=0,
    )

def test_intercept_calibration_preserves_input():
    probabilities = np.array([0.0, 0.1, 0.4, 1.0])
    outcomes = np.array([0, 0, 0, 1])

    original_probabilities = probabilities.copy()
    original_outcomes = outcomes.copy()

    probabilities.setflags(write=False)
    outcomes.setflags(write=False)

    calibrator = fit_intercept_calibration(
        probabilities,
        outcomes,
    )

    calibrated = calibrator.transform(probabilities)

    np.testing.assert_array_equal(
        probabilities,
        original_probabilities,
    )

    np.testing.assert_array_equal(
        outcomes,
        original_outcomes,
    )

    assert np.isfinite(calibrated).all()

    assert calibrated.mean() == pytest.approx(
        outcomes.mean(),
        abs=1e-12,
        rel=0,
    )

@pytest.mark.parametrize(
    "probabilities, outcomes, epsilon, error_type, message",
    [
        (
            [0.2, 0.8],
            np.array([0, 1]),
            1e-10,
            TypeError,
            "NumPy array",
        ),
        (
            np.array([0.2, np.nan]),
            np.array([0, 1]),
            1e-10,
            ValueError,
            "finite",
        ),
        (
            np.array([-0.1, 0.8]),
            np.array([0, 1]),
            1e-10,
            ValueError,
            "between 0 and 1",
        ),
        (
            np.array([0.2, 0.8]),
            np.array([0, 1, 0]),
            1e-10,
            ValueError,
            "same length",
        ),
        (
            np.array([0.2, 0.8]),
            np.array([1, 1]),
            1e-10,
            ValueError,
            "both classes",
        ),
        (
            np.array([0.2, 0.8]),
            np.array([0, 1]),
            0.5,
            ValueError,
            "strictly between",
        ),
        (
            np.array([0.2, 0.8]),
            np.array([0, 1]),
            "invalid",
            TypeError,
            "real number",
        ),
        (
            np.array([0.2, 0.8]),
            np.array([0, 1]),
            1e-20,
            ValueError,
            "too small",
        ),
    ],
)
def test_intercept_calibration_rejects_invalid_input(
    probabilities,
    outcomes,
    epsilon,
    error_type,
    message,
):
    with pytest.raises(error_type, match=message):
        fit_intercept_calibration(
            probabilities,
            outcomes,
            epsilon=epsilon,
        )

@pytest.mark.parametrize(
    "intercept, converged",
    [
        (0.0, False),
        (np.nan, True),
        (np.inf, True),
    ],
)
def test_intercept_calibration_rejects_solver_failure(
    monkeypatch,
    intercept,
    converged,
):
    def mock_brentq(*args, **kwargs):
        return intercept, SimpleNamespace(
            converged=converged,
        )

    monkeypatch.setattr(
        "underwriting.calibration.brentq",
        mock_brentq,
    )

    with pytest.raises(
        RuntimeError,
        match="failed to converge",
    ):
        fit_intercept_calibration(
            np.array([0.2, 0.8]),
            np.array([0, 1]),
        )

@pytest.mark.parametrize(
    "logits, outcomes",
    [
        (
            [-2, -1, 0, 1, 2, 3],
            [0, 1, 0, 1, 0, 1],
        ),
        (
            [-1, -1, -1, 1, 1, 1],
            [0, 0, 1, 0, 1, 1],
        ),
        (
            [-2, 2, 1, 1],
            [0, 0, 1, 1],
        ),
    ],
)
def test_logistic_calibration_accepts_identifiable_design(
    logits,
    outcomes,
):
    _validate_logistic_calibration_identifiability(
        np.array(logits, dtype=np.float64),
        np.array(outcomes, dtype=np.float64),
    )

@pytest.mark.parametrize(
    "logits, outcomes, message",
    [
        (
            [0, 0, 0, 0],
            [0, 0, 1, 1],
            "non-constant logits",
        ),
        (
            [2, 2, 2, 2],
            [0, 0, 1, 1],
            "non-constant logits",
        ),
        (
            [-2, -1, 1, 2],
            [0, 0, 1, 1],
            "separation",
        ),
        (
            [-2, -1, 1, 2],
            [1, 1, 0, 0],
            "separation",
        ),
        (
            [-2, 0, 0, 2],
            [0, 0, 1, 1],
            "separation",
        ),
        (
            [-2, 0, 0, 2],
            [1, 1, 0, 0],
            "separation",
        ),
        (
            [-2, -1, 1, 2],
            [0, 1, 1, 0],
            "not strictly positive",
        ),
        (
            [-2, -1, 0, 1, 2, 3],
            [1, 0, 1, 0, 1, 0],
            "not strictly positive",
        ),
    ],
)
def test_logistic_calibration_rejects_invalid_design(
    logits,
    outcomes,
    message,
):
    with pytest.raises(ValueError, match=message):
        _validate_logistic_calibration_identifiability(
            np.array(logits, dtype=np.float64),
            np.array(outcomes, dtype=np.float64),
        )

def test_logistic_calibration_accepts_nearly_constant_design():
    reference = 20.0
    spacing = np.spacing(reference)

    logits = reference + spacing * np.arange(6)

    outcomes = np.array(
        [0, 1, 0, 1, 0, 1],
        dtype=np.float64,
    )

    _validate_logistic_calibration_identifiability(
        logits,
        outcomes,
    )

@pytest.mark.parametrize(
    "values",
    [
        [-2, -1, 0, 1, 2],
        [3.0, 3.5, 4.8, 8.0],
        [-23.0, -1.0, 0.0, 0.5, 23.0],
    ],
)
def test_calibration_logit_standardisation(values):
    logits = np.array(values, dtype=np.float64)
    original = logits.copy()

    logits.setflags(write=False)

    standardised, centre, scale = (
        _standardise_calibration_logits(logits)
    )

    assert scale > 0.0

    assert standardised.mean() == pytest.approx(
        0.0, abs=1e-12, rel=0
    )

    assert standardised.var() == pytest.approx(
        1.0, abs=1e-12, rel=0
    )

    np.testing.assert_allclose(
        centre + scale * standardised,
        original,
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_array_equal(logits, original)


def test_calibration_standardises_nearly_constant_logits():
    reference = 20.0
    spacing = np.spacing(reference)

    logits = reference + spacing * np.arange(6)

    standardised, centre, scale = (
        _standardise_calibration_logits(logits)
    )

    assert np.isfinite(standardised).all()
    assert math.isfinite(scale)
    assert scale > 0.0

    np.testing.assert_allclose(
        centre + scale * standardised,
        logits,
        atol=spacing,
        rtol=0,
    )


def test_calibration_rejects_constant_logit_standardisation():
    with pytest.raises(ValueError, match="constant logits"):
        _standardise_calibration_logits(
            np.array([2.0, 2.0, 2.0])
        )

def test_logistic_calibration_derivatives_at_origin():
    logits = np.array([-1.0, 1.0])
    signed_outcomes = np.array([1.0, -1.0])
    parameters = np.array([0.0, 0.0])

    loss, gradient = _logistic_calibration_objective(
        parameters,
        logits,
        signed_outcomes,
    )

    hessian = _logistic_calibration_hessian(
        parameters,
        logits,
    )

    assert loss == pytest.approx(math.log(2))

    np.testing.assert_allclose(
        gradient,
        np.array([0.0, -0.5]),
        atol=1e-15,
        rtol=0,
    )

    np.testing.assert_allclose(
        hessian,
        0.25 * np.eye(2),
        atol=1e-15,
        rtol=0,
    )

@pytest.mark.parametrize(
    "slope, expected_loss, expected_gradient, expected_weight",
    [
        (40.0, math.exp(-40), -math.exp(-40), math.exp(-40)),
        (-40.0, 40.0, -1.0, math.exp(-40)),
        (1000.0, 0.0, 0.0, 0.0),
        (-1000.0, 1000.0, -1.0, 0.0),
    ],
)
def test_logistic_calibration_numerical_stability(
    slope,
    expected_loss,
    expected_gradient,
    expected_weight,
):
    logits = np.array([-1.0, 1.0])
    signed_outcomes = np.array([1.0, -1.0])
    parameters = np.array([0.0, slope])

    loss, gradient = _logistic_calibration_objective(
        parameters,
        logits,
        signed_outcomes,
    )

    hessian = _logistic_calibration_hessian(
        parameters,
        logits,
    )

    assert loss == pytest.approx(
        expected_loss,
        rel=1e-12,
        abs=0.0,
    )

    np.testing.assert_allclose(
        gradient,
        np.array([0.0, expected_gradient]),
        rtol=1e-12,
        atol=0.0,
    )

    np.testing.assert_allclose(
        hessian,
        expected_weight * np.eye(2),
        rtol=1e-12,
        atol=0.0,
    )

@pytest.mark.parametrize(
    "parameters",
    [
        [0.0, 0.0],
        [0.25, 1.3],
        [-0.7, -0.9],
        [2.5, 3.0],
    ],
)
def test_logistic_calibration_finite_difference_derivatives(
    parameters,
):
    parameters = np.array(parameters, dtype=np.float64)

    logits = np.array([-1.5, -0.4, 0.2, 0.7, 1.4])
    outcomes = np.array([0, 1, 0, 1, 1])
    signed_outcomes = 1.0 - 2.0 * outcomes

    _, analytical_gradient = (
        _logistic_calibration_objective(
            parameters,
            logits,
            signed_outcomes,
        )
    )

    analytical_hessian = _logistic_calibration_hessian(
        parameters,
        logits,
    )

    step = 1e-5

    numerical_gradient = np.zeros(2)
    numerical_hessian = np.zeros((2, 2))

    for j in range(2):
        displacement = np.zeros(2)
        displacement[j] = step

        loss_plus, gradient_plus = (
            _logistic_calibration_objective(
                parameters + displacement,
                logits,
                signed_outcomes,
            )
        )

        loss_minus, gradient_minus = (
            _logistic_calibration_objective(
                parameters - displacement,
                logits,
                signed_outcomes,
            )
        )

        numerical_gradient[j] = (
            (loss_plus - loss_minus) / (2 * step)
        )

        numerical_hessian[:, j] = (
            (gradient_plus - gradient_minus) / (2 * step)
        )

    np.testing.assert_allclose(
        analytical_gradient,
        numerical_gradient,
        rtol=1e-6,
        atol=1e-8,
    )

    np.testing.assert_allclose(
        analytical_hessian,
        numerical_hessian,
        rtol=1e-6,
        atol=1e-8,
    )

    assert np.all(
        np.linalg.eigvalsh(analytical_hessian) > 0
    )

@pytest.mark.parametrize(
    "probabilities, outcomes, epsilon, expected_a, expected_b",
    [
        (
            [1 / 3] * 3 + [2 / 3] * 5,
            [0, 0, 1, 0, 1, 1, 1, 1],
            1e-10,
            math.log(2) / 2,
            1.5,
        ),
        (
            [0.25] * 4 + [0.75] * 4,
            [0, 0, 0, 1, 0, 1, 1, 1],
            1e-10,
            0.0,
            1.0,
        ),
        (
            [0.2] * 5 + [0.8] * 2,
            [0, 0, 0, 0, 1, 0, 1],
            1e-10,
            -math.log(2),
            0.5,
        ),
        (
            [0.0] * 4 + [1.0] * 4,
            [0, 0, 0, 1, 0, 1, 1, 1],
            0.125,
            0.0,
            math.log(3) / math.log(7),
        ),
    ],
)
def test_full_logistic_calibration_analytical_solution(
    probabilities,
    outcomes,
    epsilon,
    expected_a,
    expected_b,
):
    probabilities = np.array(probabilities)
    outcomes = np.array(outcomes)

    calibrator = fit_logistic_calibration(
        probabilities,
        outcomes,
        epsilon=epsilon,
    )

    assert calibrator.intercept == pytest.approx(
        expected_a,
        abs=1e-7,
        rel=0,
    )

    assert calibrator.slope == pytest.approx(
        expected_b,
        abs=1e-7,
        rel=0,
    )

    assert calibrator.epsilon == epsilon

    calibrated = calibrator.transform(probabilities)

    for probability in np.unique(probabilities):
        mask = probabilities == probability

        np.testing.assert_allclose(
            calibrated[mask],
            outcomes[mask].mean(),
            atol=1e-7,
            rtol=0,
        )

def test_full_logistic_calibration_moment_conditions():
    probabilities = np.array(
        [0.05, 0.1, 0.2, 0.25, 0.4,
         0.55, 0.65, 0.7, 0.8, 0.95]
    )

    outcomes = np.array(
        [0, 0, 1, 0, 1, 0, 0, 1, 1, 1]
    )

    calibrator = fit_logistic_calibration(
        probabilities,
        outcomes,
    )

    calibrated = calibrator.transform(probabilities)

    logits = np.log(probabilities) - np.log1p(-probabilities)

    residuals = calibrated - outcomes

    assert residuals.mean() == pytest.approx(
        0.0,
        abs=1e-7,
        rel=0,
    )

    assert np.mean(logits * residuals) == pytest.approx(
        0.0,
        abs=1e-7,
        rel=0,
    )

    assert calibrator.slope > 0.0

def test_full_logistic_calibration_permutation_invariance():
    probabilities = np.array(
        [0.05, 0.1, 0.2, 0.25, 0.4,
         0.55, 0.65, 0.7, 0.8, 0.95]
    )

    outcomes = np.array(
        [0, 0, 1, 0, 1, 0, 0, 1, 1, 1]
    )

    original_probabilities = probabilities.copy()
    original_outcomes = outcomes.copy()

    probabilities.setflags(write=False)
    outcomes.setflags(write=False)

    calibrator = fit_logistic_calibration(
        probabilities,
        outcomes,
    )

    permuted_calibrator = fit_logistic_calibration(
        probabilities[::-1],
        outcomes[::-1],
    )

    assert permuted_calibrator.intercept == pytest.approx(
        calibrator.intercept,
        abs=1e-7,
        rel=0,
    )

    assert permuted_calibrator.slope == pytest.approx(
        calibrator.slope,
        abs=1e-7,
        rel=0,
    )

    np.testing.assert_array_equal(
        probabilities,
        original_probabilities,
    )

    np.testing.assert_array_equal(
        outcomes,
        original_outcomes,
    )

@pytest.mark.parametrize(
    "probabilities, outcomes, epsilon, message",
    [
        (
            [0.2, 0.2, 0.2, 0.2],
            [0, 0, 1, 1],
            1e-10,
            "non-constant logits",
        ),
        (
            [0.0, 1e-12, 2e-12, 5e-12],
            [0, 0, 1, 1],
            1e-10,
            "non-constant logits",
        ),
        (
            [0.1, 0.2, 0.7, 0.8],
            [0, 0, 1, 1],
            1e-10,
            "separation",
        ),
        (
            [0.1, 0.5, 0.5, 0.8],
            [0, 0, 1, 1],
            1e-10,
            "separation",
        ),
        (
            [0.2, 0.8, 0.2, 0.8],
            [0, 0, 1, 1],
            1e-10,
            "not strictly positive",
        ),
        (
            [0.1, 0.2, 0.3, 0.6, 0.8, 0.9],
            [1, 0, 1, 0, 1, 0],
            1e-10,
            "not strictly positive",
        ),
        (
            [0.2, 0.8],
            [0, 1, 0],
            1e-10,
            "same length",
        ),
        (
            [0.2, 0.8],
            [1, 1],
            1e-10,
            "both classes",
        ),
        (
            [0.2, 0.8],
            [0, 1],
            1e-20,
            "too small",
        ),
        (
            [0.2, np.nan],
            [0, 1],
            1e-10,
            "finite",
        ),
    ],
)
def test_full_logistic_calibration_rejects_invalid_input(
    probabilities,
    outcomes,
    epsilon,
    message,
):
    with pytest.raises(ValueError, match=message):
        fit_logistic_calibration(
            np.array(probabilities),
            np.array(outcomes),
            epsilon=epsilon,
        )

@pytest.mark.parametrize(
    "success, parameters, message",
    [
        (
            False,
            [0.0, 1.0],
            "failed to converge",
        ),
        (
            True,
            [np.nan, 1.0],
            "non-finite parameters",
        ),
        (
            True,
            [0.0, np.inf],
            "non-finite parameters",
        ),
        (
            True,
            [0.0, 0.0],
            "failed the optimality check",
        ),
    ],
)
def test_full_logistic_calibration_rejects_solver_failure(
    monkeypatch,
    success,
    parameters,
    message,
):
    def mock_minimize(*args, **kwargs):
        return SimpleNamespace(
            success=success,
            x=np.array(parameters),
            message="Simulated optimisation result.",
        )

    monkeypatch.setattr(
        "underwriting.calibration.minimize",
        mock_minimize,
    )

    probabilities = np.array(
        [1 / 3] * 3 + [2 / 3] * 5
    )

    outcomes = np.array(
        [0, 0, 1, 0, 1, 1, 1, 1]
    )

    with pytest.raises(RuntimeError, match=message):
        fit_logistic_calibration(
            probabilities,
            outcomes,
        )

@pytest.mark.parametrize(
    "curvature",
    [
        np.zeros((2, 2)),
        np.diag([1.0, -1.0]),
        np.array([[np.nan, 0.0], [0.0, 1.0]]),
    ],
)
def test_full_logistic_calibration_rejects_invalid_curvature(
    monkeypatch,
    curvature,
):
    def mock_minimize(*args, **kwargs):
        return SimpleNamespace(
            success=True,
            x=np.array([0.0, math.log(3)]),
            message="Simulated successful optimisation.",
        )

    def mock_hessian(*args, **kwargs):
        return curvature

    monkeypatch.setattr(
        "underwriting.calibration.minimize",
        mock_minimize,
    )

    monkeypatch.setattr(
        "underwriting.calibration._logistic_calibration_hessian",
        mock_hessian,
    )

    probabilities = np.array(
        [0.25] * 4 + [0.75] * 4
    )

    outcomes = np.array(
        [0, 0, 0, 1, 0, 1, 1, 1]
    )

    with pytest.raises(
        RuntimeError,
        match="singular or indefinite Hessian",
    ):
        fit_logistic_calibration(
            probabilities,
            outcomes,
        )

def test_full_logistic_calibration_rejects_reconstruction_error(
    monkeypatch,
):
    p_low = 0.75
    p_high = p_low + 4.0 * np.spacing(p_low)

    probabilities = np.array(
        [p_low] * 4 + [p_high] * 4
    )

    outcomes = np.array(
        [0, 0, 0, 1, 0, 1, 1, 1]
    )

    logits = _probabilities_to_logits(
        probabilities,
        epsilon=1e-10,
    )

    standardised_logits, _, _ = (
        _standardise_calibration_logits(logits)
    )

    x_low = standardised_logits[0]
    x_high = standardised_logits[-1]

    beta = (
        2.0 * math.log(3) / (x_high - x_low)
    )

    alpha = -math.log(3) - beta * x_low

    def mock_minimize(*args, **kwargs):
        return SimpleNamespace(
            success=True,
            x=np.array([alpha, beta]),
            message="Analytical calibration solution.",
        )

    monkeypatch.setattr(
        "underwriting.calibration.minimize",
        mock_minimize,
    )

    with pytest.raises(
        RuntimeError,
        match="reconstruction lost numerical precision",
    ):
        fit_logistic_calibration(
            probabilities,
            outcomes,
        )
