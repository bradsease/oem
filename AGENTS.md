# Repository Guide

## Overview

`oem` is a Python library for reading, writing, converting, comparing, and sampling CCSDS Orbit Ephemeris Message (OEM) files. Core package code is in `oem/`; tests and sample OEM files are in `tests/`.

## Development

- Use `uv` and the default virtual environment, `.venv`, for all code execution and testing.
- Set up the environment with `uv venv` and install dependencies with `uv pip install -e ".[test,tle]" black`.
- Run tests with `uv run pytest`.
- Run lint checks with `uv run flake8 oem tests --count --select=E9,F63,F7,F82 --show-source --statistics`.
- Format all Python code with Black: `uv run black .`.
- Use Black for all code formatting; do not introduce unrelated formatting changes.

## Documentation

- In `README.md`, user guides in `docs/`, and public API docstrings, document only what users need to use the public API or interpret results: behavior, parameters, return values, supported formats, errors, limitations, and numerical assumptions.
- Update relevant docs for public interface or behavior changes and inaccurate guidance, not internal-only refactors, optimizations, or test changes.
- Omit implementation details (private helpers, internal data structures, call/dispatch sequences, caching, and workarounds) from user-facing docs.
- Limit edits to the affected feature; avoid unrelated changes and implementation narratives, debugging logs, or change histories in user guides.

## Pull Requests

- Verify the final PR title and description against `git diff` and the complete commit range before submitting or updating a PR.
- Use real Markdown line breaks and describe every included change and verification result accurately.
- Request review from Brad Sease (`bradsease`) when creating a PR.
