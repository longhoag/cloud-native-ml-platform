#!/bin/bash

# Training pipeline script

set -e

echo "🏃‍♂️ Starting ML training pipeline..."

# Check if Poetry is available
if ! command -v poetry &> /dev/null; then
    echo "❌ Poetry not found. Please install Poetry first."
    exit 1
fi

# Set environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Train structured models
echo "📊 Training structured data models..."
poetry run python src/training/train_structured.py

# Train text models
echo "📝 Training text models..."
poetry run python src/training/train_text.py

# Train image models
echo "🖼️ Training image models..."
poetry run python src/training/train_image.py

# Train ensemble model
echo "🔀 Training ensemble model..."
poetry run python src/training/train_ensemble.py

echo "✅ Training pipeline completed!"
echo "📁 Models saved in: ./models/"
