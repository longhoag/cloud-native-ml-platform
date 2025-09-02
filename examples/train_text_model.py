#!/usr/bin/env python3
"""
Training example for text data model using Logistic Regression
"""

import sys
from pathlib import Path

import pandas as pd
from loguru import logger

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.text_model import LogisticRegressionTextModel


def main():
    """Train text model on processed data"""
    
    # Setup logging
    logger.add("logs/training_text.log", rotation="10 MB")
    logger.info("Starting text model training")
    
    # Load processed data
    data_path = "data/processed/AAPL/train.csv"
    
    try:
        logger.info(f"Loading data from {data_path}")
        
        # Load CSV data
        if Path(data_path).exists():
            df = pd.read_csv(data_path)
            logger.info(f"Loaded data: {df.shape}")
        else:
            logger.error(f"Data file not found: {data_path}")
            return
        
        # Check for text features
        text_cols = [col for col in df.columns if col.startswith('text_')]
        logger.info(f"Found {len(text_cols)} text features: {text_cols}")
        
        if not text_cols:
            logger.error("No text features found in the dataset")
            return
        
        # Use existing target variable
        if 'price_up' in df.columns:
            target_col = 'price_up'
            logger.info(f"Using existing target variable: {target_col}")
            up_days = df[target_col].sum()
            down_days = (1-df[target_col]).sum()
            logger.info(f"Target distribution - Up days: {up_days}, Down days: {down_days}")
        else:
            logger.error("Target variable 'price_up' not found")
            return
        
        # Check for missing values in text features
        text_missing = df[text_cols].isnull().sum()
        if text_missing.any():
            logger.warning(f"Missing values in text features:\n{text_missing[text_missing > 0]}")
            # Fill missing values with 0
            df[text_cols] = df[text_cols].fillna(0)
        
        # Initialize and train Logistic Regression model
        model = LogisticRegressionTextModel(random_state=42)
        
        # Train model
        logger.info("Training Logistic Regression text model...")
        metrics = model.train(df, target_col=target_col, test_size=0.3, hyperparameter_tuning=False)
        
        # Log results
        logger.info("Training completed!")
        logger.info(f"Metrics: {metrics}")
        
        # Get feature importance
        feature_importance = model.get_feature_importance()
        logger.info("Text feature importance (absolute coefficients):")
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        for feature, importance in sorted_features:
            logger.info(f"  {feature}: {importance:.4f}")
        
        # Save model
        model_dir = model.save_model("models/artifacts/text")
        logger.info(f"Model saved to: {model_dir}")
        
        # Test loading model
        logger.info("Testing model loading...")
        test_model = LogisticRegressionTextModel()
        test_model.load_model(model_dir)
        logger.info("Model loaded successfully!")
        
        logger.info("Text model training completed successfully")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
