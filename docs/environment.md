# Python Environment and Dependency Management

## Purpose

This document describes how to reproduce and maintain the Python
environments used by the Underwriting ML Platform.

The project uses two complementary dependency specifications:

- **`pyproject.toml`** defines the project's direct dependencies,
  their permitted version ranges and its dependency groups.
- **`requirements-lock.txt`** records the exact versions of the
  installed packages, including transitive dependencies, used in
  a verified research and development environment.

This separation allows the project to maintain flexible dependency
requirements while supporting reproducible installations.

## Environment Architecture

The project distinguishes between three dependency configurations:

| Environment | Dependencies | Purpose |
| ----------- | ------------ | ------- |
| Runtime | Project dependencies | Reusable ML functionality |
| Testing | Project dependencies and `test` group | Local testing and continuous integration |
| Research and development | Project dependencies and `dev` group | Testing, interactive research and notebook experiments |

The `dev` dependency group includes the `test` group, avoiding
duplication of testing dependency requirements.

The reusable ML package does not require JupyterLab or other
notebook-specific tools.

SciPy is declared as a direct runtime dependency because the
reusable calibration module uses its numerically stable logistic
function, scalar root-finding algorithm and multivariate numerical
optimisation functionality. It was previously installed as a
transitive dependency of scikit-learn.

The existing pinned SciPy version satisfies the declared runtime dependency requirements, so no change to the dependency snapshot was required when SciPy became a direct dependency.

## Dependency Resolution and Constraints

The dependency snapshot in `requirements-lock.txt` can be used
in two different ways:

- As a requirements file (`-r`), installing every listed package.
- As a constraints file (`-c`), restricting the versions of packages
  required by the requested installation without installing
  unrelated packages.

Using the snapshot as a constraints file allows the runtime and
testing environments to share the verified dependency versions
without installing the complete research environment.

The snapshot was generated using Python 3.15.2 on Windows.

It records pinned package versions, but not package hashes,
platform-specific wheel selections or the complete build environment.
It should therefore be treated as a verified dependency snapshot
rather than a fully portable, immutable lock file.

## Creating the Environment

The project requires Python 3.15.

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

The following installation commands assume that the virtual
environment is active.

## Installing Dependencies

### Runtime Environment

Install the reusable ML package and its runtime dependencies:

```bash
python -m pip install -c requirements-lock.txt -e .
```

This configuration supports the reusable ML components without
requiring automated testing or interactive research tools.

Using an existing trained model additionally requires access to
the corresponding model artefact.

### Testing Environment

Install the project and the dedicated testing dependency group:

```bash
python -m pip install -c requirements-lock.txt -e . --group test
```

This configuration supports the complete automated test suite
without installing the notebook-related dependencies.

The testing environment has been independently verified locally
on Windows and through GitHub Actions on Windows and Linux.

### Research and Development Environment

The project's research and development tools are defined in
the `dev` dependency group.

A constrained installation can be requested using:

```bash
python -m pip install -c requirements-lock.txt -e . --group dev
```

However, during verification on Windows with Python 3.15,
PyYAML 6.0.3 did not provide a compatible precompiled wheel.
Its default source installation required Microsoft C++ Build Tools.

The installation succeeded by disabling PyYAML's optional
C extension:

```bash
PYYAML_FORCE_LIBYAML=0 python -m pip install --no-binary=PyYAML PyYAML==6.0.3
```

This workaround was successfully tested without installing
Microsoft C++ Build Tools.

### Reproducing the Complete Verified Research Environment

To reproduce the original development environment, create a fresh
virtual environment and upgrade pip as described above.

On Windows, install PyYAML using the workaround if required.

Next, install the complete dependency snapshot:

```bash
python -m pip install -r requirements-lock.txt
```

Finally, install the project in editable mode without modifying
the installed runtime dependencies:

```bash
python -m pip install --no-deps -e .
```

The complete research environment was independently reconstructed
and verified using Python 3.15.2 on Windows.

Its compatibility with Linux and other operating systems has
not yet been independently established.

## Verifying the Environment

Check that the installed packages have no missing or conflicting
dependencies:

```bash
python -m pip check
```

For testing and research environments, run the automated test suite:

```bash
python -m pytest -q
```

The automated tests use small synthetic datasets and do not require
the complete LendingClub dataset or the persisted underwriting model.

Successful execution verifies the tested software components,
but does not constitute a complete reproduction of the modelling
experiments or a comprehensive assessment of production readiness.

## Continuous Integration

Continuous integration is implemented using GitHub Actions.

The workflow is defined in:

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml)

It is triggered by:

- Pushes to the `main` branch.
- Pull requests targeting the `main` branch.
- Manual execution through GitHub Actions.

The workflow uses an operating system matrix to execute independent
testing jobs on Windows and Linux.

| Configuration | Value |
| ------------- | ----- |
| Windows runner | `windows-latest` |
| Linux runner | `ubuntu-latest` |
| Python version | 3.15.2 |
| Dependency configuration | Constrained testing environment |
| Job timeout | 15 minutes |
| Matrix fail-fast | Disabled |

Each job performs the following operations:

1. Check out the repository.
2. Configure the Python interpreter.
3. Upgrade pip.
4. Install the project and testing dependencies using
   `requirements-lock.txt` as a constraints file.
5. Verify dependency consistency using `pip check`.
6. Execute the complete automated test suite using pytest.

Both operating systems have successfully executed the automated
test suite using the same dependency constraints file.

Local testing remains part of the development workflow. Continuous
integration complements local testing by independently verifying
the committed code in fresh hosted environments.

Workflow execution history is available through the repository's
[Actions tab](https://github.com/robertoalamino/underwriting-ml-platform/actions).

The current workflow verifies the reusable ML package and its
automated tests. It does not execute the exploratory notebooks,
perform full-scale model training or deploy the application.

## Maintaining Dependencies

`pyproject.toml` is the authoritative specification of the project's
direct dependencies, permitted version ranges and dependency groups.

`requirements-lock.txt` is the authoritative snapshot of the
verified dependency versions.

When dependencies are intentionally updated:

1. Modify `pyproject.toml` if the project's dependency requirements
   or dependency groups have changed.
2. Install the updated dependencies in a clean research and
   development environment.
3. Run the automated tests and check dependency consistency.
4. Regenerate the complete dependency snapshot:

   ```bash
   python -m pip freeze --exclude-editable > requirements-lock.txt
   ```

5. Reconstruct a clean research environment from the updated
   snapshot and repeat the verification checks.
6. Verify the constrained testing environment independently.
7. Review and commit the dependency changes.
8. Confirm successful continuous integration on Windows and Linux.

Changes to dependency requirements and the corresponding snapshot
should be committed together whenever the snapshot requires updating.

The complete dependency snapshot must not be regenerated from
the minimal testing or runtime environment, as doing so would
discard the research-specific dependency versions.

The snapshot should only be updated after the resulting environment
has been verified.

## Current Verification Scope

| Environment | Windows | Linux |
| ----------- | ------- | ----- |
| Complete locked research environment | Verified | Not yet verified |
| Constrained testing environment | Verified | Verified |
| Standalone minimal runtime installation | Not independently verified | Not independently verified |

The runtime dependencies are exercised within the verified testing
environments. A separate runtime-only installation has not yet
been independently tested.

Compatibility with Python versions other than 3.15.2 has not
yet been independently established.
