from dataclasses import FrozenInstanceError

import math
import numpy as np
import pytest

from underwriting.calibration import (
    LogisticCalibrator,
    _probabilities_to_logits,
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
