
#!/bin/bash

set -e

# Project directory
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Virtual environment path
VENV_DIR="$ROOT_DIR/.venv-concrete"

# Python version
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

# Check if Python is installed
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: Python 3.12 was not found."
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
"$PYTHON_BIN" -m venv "$VENV_DIR"

# Install dependencies
echo "Installing dependencies..."
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install -r "$ROOT_DIR/requirements.txt"

# Check dependencies
echo "Checking installed packages..."
"$VENV_DIR/bin/python" -m pip check

echo ""
echo "Setup completed successfully!"
echo "To activate the environment, run:"
echo "source .venv-concrete/bin/activate"
