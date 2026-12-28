# Underwriting ML Platform

[![Continuous Integration](https://github.com/robertoalamino/underwriting-ml-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/robertoalamino/underwriting-ml-platform/actions/workflows/ci.yml)

**A reproducible machine learning project for credit risk modelling, probability calibration and underwriting decision optimisation.**

This project explores the development of an end-to-end machine learning (ML) platform for consumer credit underwriting, combining statistical modelling, predictive analytics, software engineering and MLOps.

The initial implementation focuses on estimating credit risk using historical LendingClub loan data, with particular attention to chronological validation, probability calibration and the reliability of predictions across different lending cohorts.

The project is being developed incrementally, from exploratory analysis and baseline modelling towards a reproducible, tested and deployable ML system incorporating experiment tracking, automated pipelines, monitoring and model governance.

**Current status:** Active development. The existing implementation provides a retrospective modelling baseline, not a production-ready underwriting decision system.

## Key Results

The initial modelling experiment uses regularised logistic regression to estimate credit risk using the historical LendingClub loan dataset, available from [Zenodo](https://zenodo.org/records/11295916)
([DOI: 10.5281/zenodo.11295916](https://doi.org/10.5281/zenodo.11295916)).

The model is trained on loans originated between 2007 and 2015, with 2016 used for validation and probability recalibration, and 2017 reserved for evaluating the resulting predictions.

The following results were obtained on the 2017 test cohort (169,117 loans):

| Metric            | Original model | Intercept correction | Intercept and slope correction |
| ----------------- | -------------: | -------------------: | -----------------------------: |
| ROC-AUC           |         0.6729 |               0.6729 |                         0.6729 |
| Average precision |         0.3640 |               0.3640 |                         0.3640 |
| Log loss          |         0.5223 |               0.5136 |                         0.5134 |

The original model systematically underestimated the observed default rate in the 2017 cohort. The mean predicted default probability was approximately 18%, compared with an observed default rate of 23.13%. Recalibration parameters estimated using the 2016 validation cohort improved probabilistic predictions on the independent 2017 test cohort, reducing log loss without affecting ROC-AUC. Following recalibration, the mean predicted default probability increased to approximately 22.33%.

These results demonstrate the importance of distinguishing between a model's ability to rank borrowers by risk and the reliability of its estimated probabilities.

The reported recalibration results were obtained in the exploratory modelling experiment. The currently persisted model contains the fitted preprocessing and logistic regression pipeline but does not incorporate the subsequent probability calibration corrections.

Reusable intercept-only and full logistic calibration estimation
and transformation functionality has now been implemented and tested.
The implementation includes mathematical identifiability checks,
numerically stable objective functions and derivatives, and explicit
optimisation verification.

The reusable estimators have been verified using synthetic datasets
and analytical reference solutions. Reproduction of the historical
calibration experiment using these estimators and integration with
model persistence and inference remain under development.

The experiment is retrospective and subject to limitations arising from selective loan acceptance, outcome availability and differences between origination cohorts. These limitations are discussed in the
[Limitations](#limitations) section below.

## Dataset and Reproducibility

### Data Source

The project uses a curated LendingClub loan dataset available from Zenodo:

- Dataset: [LendingClub loan data](https://zenodo.org/records/11295916)
- DOI: [10.5281/zenodo.11295916](https://doi.org/10.5281/zenodo.11295916)
- Observations: 1,347,681 loans
- Target variable: `Default` (0 = Fully Paid, 1 = Charged Off)

The dataset contains historical information about accepted loans and their eventual outcomes. It does not include the full population of loan applicants, including rejected applications.

### Obtaining the Data

The dataset is not included in this repository.

1. Download the dataset from the Zenodo record linked above.
2. Create the directory `data/raw/` in the project root.
3. Place the CSV file in that directory using the following name:

   `data/raw/LC_loans_granting_model_dataset.csv`

The `data/raw/` directory is excluded from version control through
`.gitignore`.

### Python Environment

The project requires Python 3.15 and separates its runtime,
testing and research dependencies.

From the repository root, create and activate a virtual environment.

On Windows using Git Bash:

```bash
py -3.15 -m venv .venv
source .venv/Scripts/activate
```

On Linux:

```bash
python3.15 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

#### Runtime environment

To install the reusable ML package without testing or notebook tools:

```bash
python -m pip install -c requirements-lock.txt -e .
```

#### Testing environment

To install the package and its automated testing dependencies:

```bash
python -m pip install -c requirements-lock.txt -e . --group test
```

Verify the installation:

```bash
python -m pip check
python -m pytest -q
```

#### Research and development environment

Reproducing the exploratory notebook experiments requires the full
research and development environment, including JupyterLab and
visualisation tools.

The complete dependency snapshot was generated and independently
verified using Python 3.15.2 on Windows.

For installation instructions, including the Windows-specific
PyYAML workaround, see
[Environment and Dependencies](docs/environment.md).

The minimal testing environment has been independently verified
on Windows and Linux through GitHub Actions using Python 3.15.2.

Cross-platform compatibility of the complete research environment
has not yet been independently established.

### Reproducing the Experiments

The existing experiments are organised into two Jupyter notebooks:

1. `notebooks/01_data_exploration.ipynb`:
   exploratory analysis of the LendingClub dataset.

2. `notebooks/02_logistic_regression_baseline.ipynb`:
   preprocessing, temporal partitioning, logistic regression
   modelling, probability calibration and evaluation.

Run JupyterLab from the repository root:

```bash
jupyter lab
```

Execute the notebooks in numerical order, using the virtual environment as the Python kernel.

The modelling experiment uses the following chronological partitions:

| Partition  | Origination years | Number of loans |
| ---------- | ----------------- | --------------: |
| Training   | 2007–2015         |         829,347 |
| Validation | 2016              |         293,057 |
| Test       | 2017              |         169,117 |
| Diagnostic | 2018              |          56,160 |

The 2018 cohort is reserved for diagnostic investigation because its observed outcomes are particularly susceptible to loan-maturity bias.

### Model Inference

The project provides a reusable inference interface for loading a
previously fitted scikit-learn pipeline and estimating default
probabilities independently of the exploratory notebooks.

After generating the model artefact through the modelling experiment,
the following example can be executed from the repository root:

```python
import pandas as pd

from underwriting.inference import (
    load_model,
    predict_default_probability,
)
from underwriting.schema import extract_input_schema

pipeline = load_model("models/logistic_regression_pipeline.joblib")

schema = extract_input_schema(pipeline)
print(schema)

applicants = pd.DataFrame({
    "fico_n": [720],
    "dti_n": [15.0],
    "revenue": [60000.0],
    "loan_amnt": [10000.0],
    "emp_length": ["5 years"],
    "purpose": ["car"],
    "home_ownership_n": ["RENT"],
    "addr_state": ["CA"],
})

probabilities = predict_default_probability(pipeline, applicants)

print(probabilities)
```

The inference function returns a one-dimensional NumPy array
containing the estimated probability of default for each observation,
preserving the input row order.

The example uses synthetic input values to demonstrate the inference
interface and is not intended to represent an economically validated
loan application.

The current persisted pipeline produces probabilities that do not
incorporate the subsequent calibration corrections investigated in
the modelling experiment.

### Input Validation

The inference interface automatically validates applicant data before
executing the predictive pipeline.

The structural input schema is extracted from the fitted preprocessing
pipeline rather than defined through a hard-coded list of features.
This allows the expected input features to remain consistent with
the configuration of the fitted model.

The schema identifies the required numerical and categorical features
and can be inspected independently using `extract_input_schema()`.

The current validation contract is as follows:

| Input property | Validation policy |
| -------------- | ----------------- |
| Input container | A non-empty pandas DataFrame |
| Column names | Unique strings |
| Required features | All model-required features must be present |
| Additional features | Permitted and discarded during preprocessing |
| Column ordering | Arbitrary |
| Numerical features | Real integer or floating-point data types |
| Infinite numerical values | Rejected |
| Numerical missing values | Supported through compatible numerical data types |
| Categorical features | Non-missing values must be strings |
| Categorical missing values | Must be represented by floating-point NaN |
| Previously unseen categories | Permitted and handled by the fitted encoder |

Invalid inputs raise descriptive `TypeError` or `ValueError`
exceptions before prediction is executed.

Validation does not modify the supplied DataFrame or automatically
convert unsupported input representations.

The validation contract is designed for the preprocessing architecture
implemented in this project. It does not guarantee compatibility with
arbitrary scikit-learn pipelines.

The current implementation provides structural and data-type validation.
Domain-specific constraints, including economically meaningful numerical
ranges, permissible categorical domains and cross-feature consistency,
remain subject to further development.

### Probability Calibration

The project provides reusable logistic probability calibration
functionality in `underwriting.calibration`.

The `LogisticCalibrator` class represents an immutable calibration
transformation defined by an intercept, a strictly positive slope
and a probability clipping threshold.

Two maximum-likelihood calibration estimators are implemented:

- `fit_intercept_calibration()` estimates the intercept while
  fixing the slope at one.
- `fit_logistic_calibration()` jointly estimates the intercept
  and slope.

The implementation incorporates:

- Validation of probabilities, binary outcomes and calibration
  parameters.
- Numerically stable probability-to-logit transformations and
  probability clipping.
- Analytically justified root bracketing for intercept-only
  calibration.
- Detection of non-identifiability, complete separation and
  quasi-complete separation.
- Standardisation of logits for numerical optimisation.
- Numerically stable evaluation of the negative log-likelihood,
  gradient and Hessian.
- Explicit verification of optimisation results, slope positivity,
  numerical curvature and coefficient reconstruction.
- Detection of arithmetic overflow during prediction.

The following example demonstrates both estimators using
synthetic calibration data:

```python
import numpy as np

from underwriting.calibration import (
    fit_intercept_calibration,
    fit_logistic_calibration,
)

validation_probabilities = np.array(
    [1 / 3] * 3 + [2 / 3] * 5
)

validation_outcomes = np.array(
    [0, 0, 1, 0, 1, 1, 1, 1]
)

intercept_calibrator = fit_intercept_calibration(
    validation_probabilities,
    validation_outcomes,
)

logistic_calibrator = fit_logistic_calibration(
    validation_probabilities,
    validation_outcomes,
)

new_probabilities = np.array([0.2, 0.5, 0.8])

intercept_corrected = intercept_calibrator.transform(
    new_probabilities
)

logistic_corrected = logistic_calibrator.transform(
    new_probabilities
)
```

Calibration parameters should be estimated using a separate
calibration dataset after training the underlying predictive model.
Evaluation should then be performed on independent data without
refitting either the predictive model or the calibrator.

The current implementation provides standalone calibration
estimation and transformation. Integration with model persistence
and the inference interface remains under development.

The mathematical derivations and numerical considerations are
documented in the [Mathematical Formulation](docs/maths-formulation.tex).

### Automated Tests

Run the automated test suite from the repository root:

```bash
python -m pytest -q
```

The current test suite covers:

- Chronological data partitioning and temporal data validation.
- Numerical and categorical feature preprocessing.
- Logistic regression model training.
- Model persistence and prediction consistency.
- Model inference and identification of the default class.
- Structural schema construction and internal consistency.
- Schema extraction from fitted preprocessing pipelines.
- Structural, numerical and categorical input validation.
- Supported and unsupported missing-value representations.
- Prediction invariance under column reordering, additional
  features and equivalent input representations.
- Rejection of invalid applicant data before prediction.
- Calibration parameter validation and immutability.
- Probability input validation and clipping.
- Numerically stable probability-to-logit conversion.
- Logistic calibration transformation and analytical consistency.
- Floating-point precision, saturation and overflow handling.
- Monotonicity and preservation of input observation order.
- Binary calibration outcome validation.
- Intercept-only and full logistic calibration parameter estimation.
- Verification against independently derived analytical solutions.
- Identifiability and separation detection.
- Severe class imbalance and numerical boundary conditions.
- Analytical gradient and Hessian verification using finite differences.
- Maximum-likelihood moment conditions.
- Calibration permutation invariance and input preservation.
- Optimisation failure handling and coefficient reconstruction checks.

The test suite uses small synthetic datasets to verify individual
components and their integration without requiring access to the
full LendingClub dataset or the persisted underwriting model.

The same automated test suite is executed through GitHub Actions
on Windows and Linux using Python 3.15.2.

The continuous integration workflow is triggered by pushes to
`main`, pull requests targeting `main`, and manual execution.

Each job independently installs the package and its testing
dependencies, verifies dependency consistency and executes the
complete automated test suite.

The workflow configuration is available in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).
Execution results are available through the repository's
[Actions tab](https://github.com/robertoalamino/underwriting-ml-platform/actions).

The testing environment does not require JupyterLab or other
notebook-specific dependencies.

Compatibility with the actual persisted underwriting model has also
been verified separately through a smoke test.

These tests do not yet constitute a complete end-to-end reproduction
of the modelling experiments or a comprehensive assessment of
production readiness.

Additional tests will be introduced as the project develops,
including calibrated model persistence and inference, domain-specific
data validation, automated experiment reproduction and deployment
verification.

## Decision Problem

The ultimate objective of the platform is to support consumer credit underwriting decisions by combining predictive modelling with economic decision optimisation.

### Predictive Modelling

The intended predictive task is to estimate the probability
of default conditional on the information available about
the loan and borrower:

$$
\mathbb{P}(Y=1 \mid \mathbf{X}=\mathbf{x}).
$$

Here, $\mathbf{X}$ denotes the random feature vector,
$\mathbf{x}$ its realisation, and $Y$ the binary loan outcome,
with $Y=1$ representing a charged-off loan.

The fitted baseline model estimates this risk through the
probability function $p(\mathbf{x})$.

Because the historical dataset contains only accepted loans
with observed outcomes, the model does not directly estimate
the default probability for the entire population of credit
applicants.

The current implementation focuses on three aspects:

1. **Discrimination:** How effectively does the model distinguish between loans with different observed outcomes?

2. **Calibration:** How closely do predicted probabilities correspond to observed default rates?

3. **Temporal generalisation:** How reliably does the model perform on lending cohorts originating after the training period?

### Underwriting Decision Optimisation

Predicting credit risk is only one component of an underwriting decision system.

A complete system must also consider the economic consequences of approving or rejecting an application, including expected returns, potential losses and lending constraints.

The intended decision framework therefore separates:

1. **Risk estimation:** Predict the probability of an adverse credit outcome.

2. **Probability calibration:** Assess and, where necessary, correct the reliability of the estimated probabilities.

3. **Economic evaluation:** Estimate the expected value of alternative lending decisions.

4. **Decision optimisation:** Select lending decisions that maximise an appropriate economic objective subject to
   operational, regulatory and risk constraints.

The current project implements the initial predictive modelling
stage and standalone probability calibration estimation and
transformation. Integration of the calibrated model into the
reusable modelling and inference workflow, followed by economic
decision optimisation, remains part of the development roadmap.

## Mathematical Foundations

The project maintains a dedicated mathematical reference document
describing the statistical foundations, analytical derivations and
numerical considerations underlying the implemented methods.

The document covers credit risk estimation, feature preprocessing,
regularised logistic regression, predictive performance metrics
and probability calibration, including the mathematical justification
for numerical stability safeguards.

The document is maintained alongside the software and extended as
the mathematical framework develops.

The mathematical formulation is the authoritative reference
for mathematical notation throughout the project. All
mathematical expressions in the documentation, notebooks and
future technical developments should follow the conventions
established in that document.

- [Mathematical Formulation (LaTeX source)](docs/maths-formulation.tex)

The PDF can be generated by compiling the LaTeX source.

## Repository Structure

The main files and directories of the repository are organised as follows:

```text
underwriting-ml-platform/
├── .github/
│   └── workflows/
│       └── ci.yml
├── docs/
│   ├── environment.md
│   ├── maths-formulation.tex
│   └── problem_definition.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_logistic_regression_baseline.ipynb
├── src/
│   └── underwriting/
│       ├── __init__.py
│       ├── calibration.py
│       ├── data.py
│       ├── inference.py
│       ├── preprocessing.py
│       ├── schema.py
│       └── training.py
├── tests/
│   ├── test_calibration.py
│   ├── test_data.py
│   ├── test_inference.py
│   ├── test_input_validation.py
│   ├── test_model_persistence.py
│   ├── test_preprocessing.py
│   ├── test_schema.py
│   └── test_training.py
├── .gitattributes
├── .gitignore
├── pyproject.toml
├── requirements-lock.txt
└── README.md
```

## Limitations

The current implementation is a retrospective modelling study using historical LendingClub loans. Several limitations must be considered when interpreting its results.

### Selection Bias

The most important limitation is that the dataset contains accepted loans with observed outcomes, rather
than the complete population of credit applications.

Consequently, the model is trained on borrowers who passed historical lending selection procedures. Its predictions cannot automatically be generalised to rejected applicants or to alternative underwriting policies.

### Outcome Definition and Loan Maturity

The target variable distinguishes loans classified as *Fully Paid* from those classified as *Charged Off*.

This is not equivalent to estimating the probability of default within a fixed time horizon. Loans originated in different periods may have different opportunities to reach their final observed outcomes.

The 2018 cohort is therefore treated separately for diagnostic purposes because, being the most recent cohort and last available year of data, its outcome distribution is particularly susceptible to loan-maturity bias.

### Temporal Distribution Shifts

Borrower characteristics, lending policies and economic conditions may change over time.

The project uses chronological training, validation and test partitions to investigate generalisation across lending cohorts. However, successful performance on historical cohorts does not guarantee equivalent performance under future conditions.

### Model Scope

The current baseline uses regularised logistic regression and a limited set of borrower and loan characteristics.

The reported results establish an initial reference point rather than the best achievable predictive performance.

In particular, the project has not yet implemented a complete economic decision model, a comprehensive fairness assessment, production monitoring or its deployment infrastructure.

### Interpretation

The model's predictions represent statistical correlations within the available historical data. **They should not be interpreted as causal effects or used directly to make real-world lending decisions without further validation, governance and appropriate regulatory safeguards.**

## Development Roadmap

The project is being developed incrementally, combining statistical modelling with software engineering and MLOps practices. 

The project's roadmap is organised into the five stages listed below.

### 1. Data Exploration and Baseline Modelling

**Status: Initial implementation completed**

- [x] Define the underwriting problem and modelling objectives.
- [x] Explore the historical LendingClub dataset.
- [x] Implement chronological training, validation and test partitions.
- [x] Develop a preprocessing pipeline for numerical and categorical features.
- [x] Train a regularised logistic regression baseline.
- [x] Evaluate discrimination and probabilistic performance.
- [x] Investigate probability calibration across temporal cohorts.

### 2. Reproducible ML Engineering

**Status: In progress**

- [x] Establish the Python project structure.
- [x] Implement reusable data partitioning and preprocessing modules.
- [x] Extract baseline model training into a reusable Python module.
- [x] Introduce automated tests for data partitioning, preprocessing, training and model persistence.
- [x] Establish pinned dependencies and verify environment reproducibility.
- [x] Implement and test a reusable inference interface.
- [x] Implement and test structural input schema validation.
- [x] Separate runtime, testing and research dependencies.
- [x] Establish cross-platform continuous integration using GitHub Actions.
- [x] Implement and test a numerically stable logistic calibration transformation.
- [x] Implement and test intercept-only calibration parameter estimation.
- [x] Implement and test intercept and slope calibration parameter estimation.
- [ ] Integrate probability calibration into the reusable modelling and inference pipeline.
- [ ] Implement a reproducible end-to-end training and evaluation workflow.
- [ ] Introduce experiment tracking and model versioning.
- [ ] Establish a documented testing strategy and acceptance criteria.
- [ ] Expand automated testing and domain-specific data validation.

### 3. Underwriting Decision Optimisation

**Status: Planned**

- [ ] Develop an economic framework for credit approval decisions.
- [ ] Incorporate expected returns, losses and lending constraints.
- [ ] Investigate risk-based approval thresholds.
- [ ] Evaluate predictive performance against economic outcomes.
- [ ] Analyse the sensitivity of decisions to modelling assumptions.

### 4. Deployment and MLOps

**Status: Planned**

- [ ] Containerise the application using Docker.
- [ ] Introduce automated continuous deployment workflows.
- [ ] Implement API-based model serving.
- [ ] Investigate cloud deployment using Microsoft Azure.
- [ ] Develop data and model monitoring.
- [ ] Implement drift detection and model performance reporting.

### 5. Explainability and Model Governance

**Status: Planned**

- [ ] Introduce model explainability and feature attribution.
- [ ] Investigate fairness and potential sources of bias.
- [ ] Develop model documentation and governance procedures.
- [ ] Define monitoring, validation and retraining policies.

The roadmap represents the intended development as it is at the moment rather than a commitment
to a fixed implementation schedule. Priorities may change and evolve as the project progresses.