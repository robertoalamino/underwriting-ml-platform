
# Python Environment and Dependency Management

## Purpose

This document describes how to reproduce and maintain the Python environment used by the Underwriting ML Platform.

The project uses two complementary dependency specifications:

- **`pyproject.toml`** defines the project's direct dependencies, their permitted version ranges, and the development dependency group.
- **`requirements-lock.txt`** records the exact versions of the installed packages, including transitive dependencies, used in a verified development environment.

This separation allows the project to maintain flexible dependency requirements while providing a reproducible environment for development and testing.

The current dependency lock was generated and independently verified using Python 3.15.2 on Windows. Compatibility with other operating systems and Python versions has not yet been independently established.

## Creating the Environment

The following instructions assume Windows with Python 3.15 installed and Git Bash as the terminal.

From the repository root, create a virtual environment:

```bash
py -3.15 -m venv .venv
```

The commands below invoke the virtual environment's Python interpreter directly, so activation is not required.

## Installing Dependencies

### Development environment

The project's direct dependencies and development tools are defined in `pyproject.toml`.

Normally, they can be installed using:

```bash
.venv/Scripts/python.exe -m pip install -e . --group dev
```

However, during verification on Windows with Python 3.15, PyYAML 6.0.3 did not provide a compatible precompiled wheel. Its default source installation required Microsoft C++ Build Tools.

The installation succeeded by disabling PyYAML's optional C extension:

```bash
PYYAML_FORCE_LIBYAML=0 .venv/Scripts/python.exe -m pip install --no-binary=PyYAML PyYAML==6.0.3
```

After installing PyYAML, install the project and development dependencies:

```bash
.venv/Scripts/python.exe -m pip install -e . --group dev
```

This procedure was successfully tested without installing Microsoft C++ Build Tools.

### Reproducing the verified environment

For reproducibility, use `requirements-lock.txt` rather than resolving the dependency versions again.

Create a fresh virtual environment, then install PyYAML using the workaround above.

Next, install the locked dependencies:

```bash
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
```

Finally, install the project in editable mode without modifying the locked dependencies:

```bash
.venv/Scripts/python.exe -m pip install --no-deps -e .
```

The lock file records pinned package versions, but not package hashes or platform-specific wheel selections. It should therefore be treated as a verified dependency snapshot rather than a fully portable lock.

## Verifying the Environment

Check that the installed packages have no missing or conflicting dependencies:

```bash
.venv/Scripts/python.exe -m pip check
```

Run the automated test suite:

```bash
.venv/Scripts/python.exe -m pytest -q
```

The Python 3.15.2 environment was independently reconstructed from `requirements-lock.txt` and passed both checks, with seven automated tests passing.

## Maintaining Dependencies

`pyproject.toml` is the authoritative specification of the project's direct dependencies and permitted version ranges.

When dependencies are intentionally updated:

1. Modify `pyproject.toml` if the project's dependency requirements have changed.
2. Install the updated dependencies in a development environment.
3. Run the automated tests and check dependency consistency.
4. Regenerate the dependency snapshot:

   ```bash
   .venv/Scripts/python.exe -m pip freeze --exclude-editable > requirements-lock.txt
   ```

5. Reconstruct a clean environment from the updated lock file and repeat the verification checks.

Commit changes to `pyproject.toml` and `requirements-lock.txt` together when updating dependency requirements.

The lock file should only be updated after the resulting environment has been verified.
