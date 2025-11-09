#!/usr/bin/env bash
# Development quality check script
# Runs linting, type checking, and tests

set -e

echo "Running development checks..."

# Check if we're in the project root
if [ ! -f "requirements.txt" ]; then
    echo "Error: Must run from project root"
    exit 1
fi

# Run ruff
echo "Running ruff..."
ruff check . || {
    echo "Ruff checks failed"
    exit 1
}

# Run mypy
echo "Running mypy..."
mypy src || {
    echo "Type checking failed"
    exit 1
}

# Run pytest
echo "Running pytest..."
pytest -q || {
    echo "Tests failed"
    exit 1
}

echo "All checks passed!"

