#!/usr/bin/env python3
"""
Training example for structured data model using XGBoost
"""

import sys
from pathlib import Path

import pandas as pd
from loguru import logger

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.structured_model import XGBoostModel


def main():
    """Train structured model on processed data"""
    
    # Setup logging
    logger.add("logs/training_structured.log", rotation="10 MB")
    logger.info("Starting structured model training")
    
    # Load processed data
    data_path = "data/processed/AAPL/train.csv"
    
    try:
        logger.info(f"Loading data from {data_path}")
        
        # Try to load as CSV first (our current format)
        if Path(data_path).exists():
            df = pd.read_csv(data_path)
            logger.info(f"Loaded data: {df.shape}")
        else:
            logger.error(f"Data file not found: {data_path}")
            return
        
        # Check data structure
        logger.info(f"Columns: {list(df.columns)}")
        logger.info(f"Data types:\n{df.dtypes}")
        
        # Use existing target variable or create one
        if 'price_up' in df.columns:
            target_col = 'price_up'
            logger.info(f"Using existing target variable: {target_col}")
            up_days = df[target_col].sum()
            down_days = (1-df[target_col]).sum()
            logger.info(f"Target distribution - Up days: {up_days}, Down days: {down_days}")
        elif 'Close' in df.columns and 'return_1d' in df.columns:
            # Create target from return if available
            df['target'] = (df['return_1d'] > 0).astype(int)
            target_col = 'target'
            up_days = df[target_col].sum()
            down_days = (1-df[target_col]).sum()
            logger.info(f"Created target from return_1d - Up days: {up_days}, Down days: {down_days}")
        else:
            logger.error("No suitable target variable found")
            return
        
        # Initialize and train XGBoost model
        model = XGBoostModel(task_type='classification', random_state=42)
        
        # Train model
        logger.info("Training XGBoost model...")
        metrics = model.train(df, target_col=target_col, test_size=0.3, hyperparameter_tuning=False)
        
        # Log results
        logger.info("Training completed!")
        logger.info(f"Metrics: {metrics}")
        
        # Get feature importance
        feature_importance = model.get_feature_importance()
        logger.info("Top 10 most important features:")
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        for feature, importance in sorted_features[:10]:
            logger.info(f"  {feature}: {importance:.4f}")
        
        # Save model
        model_dir = model.save_model("models/artifacts/structured")
        logger.info(f"Model saved to: {model_dir}")
        
        # Test loading model
        logger.info("Testing model loading...")
        test_model = XGBoostModel()
        test_model.load_model(model_dir)
        logger.info("Model loaded successfully!")
        
        logger.info("Structured model training completed successfully")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
