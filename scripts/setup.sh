#!/bin/bash

# Setup script for Cloud-Native ML Platform

set -e

echo "🚀 Setting up Cloud-Native ML Platform..."

# Check if Python 3.9+ is installed
python_version=$(python3 --version 2>&1 | grep -o '[0-9]\+\.[0-9]\+' | head -1)
if [[ $(echo "$python_version >= 3.9" | bc -l) -eq 0 ]]; then
    echo "❌ Python 3.9+ is required. Current version: $python_version"
    exit 1
fi

echo "✅ Python version: $python_version"

# Check if Poetry is installed
if ! command -v poetry &> /dev/null; then
    echo "📦 Poetry not found. Installing Poetry..."
    curl -sSL https://install.python-poetry.org | python3 -
    export PATH="$HOME/.local/bin:$PATH"
else
    echo "✅ Poetry is already installed"
fi

# Install dependencies with Poetry
echo "📚 Installing dependencies with Poetry..."
poetry install

# Create data directory
if [ ! -d "data" ]; then
    echo "📁 Creating data directory..."
    mkdir -p data
fi

# Create models directory
if [ ! -d "models" ]; then
    echo "🤖 Creating models directory..."
    mkdir -p models
fi

# Create logs directory
if [ ! -d "logs" ]; then
    echo "📝 Creating logs directory..."
    mkdir -p logs
fi

# Copy environment template
if [ ! -f ".env" ]; then
    echo "🔧 Creating .env file from template..."
    cp .env.example .env
    echo "⚠️  Please edit .env file with your actual configuration values"
fi

# Set up pre-commit hooks
echo "🔧 Setting up pre-commit hooks..."
poetry run pre-commit install

echo "✅ Setup complete!"
echo ""
echo "🔥 Next steps:"
echo "1. Edit .env file with your API keys and configuration"
echo "2. Run the development server: poetry run uvicorn src.serving.api:app --reload"
echo "3. Or activate the poetry shell: poetry shell"
echo "4. Open http://localhost:8000 in your browser"
