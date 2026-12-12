# Contributing Guidelines

Thank you for contributing to the **Customer Churn Prediction System**!

## Development Setup
1. Create a virtual environment with Python 3.10+.
2. Install package and development tools:
   ```bash
   pip install -e ".[dev]"
   ```
3. Run the end-to-end pipeline:
   ```bash
   python -m churn_system.cli run-all
   ```

## Code Standards & Quality Checks
Before opening a pull request, verify all checks pass locally:
- **Code Formatting**: `black src tests` (100-char line length)
- **Linting**: `flake8 src tests`
- **Testing**: `pytest`

## Branching & Commit Convention
- Branch from `main` using `feat/<short-name>`, `fix/<short-name>`, or `docs/<short-name>`.
- Use clear, imperative commit messages (e.g., `Add threshold sensitivity table to model evaluator`).
