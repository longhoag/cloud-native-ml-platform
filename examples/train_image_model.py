#!/usr/bin/env python3
"""
Training example for image data model using ResNet18
"""

import sys
from pathlib import Path

import pandas as pd
from loguru import logger

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.image_model import ResNet18ImageModel


def main():
    """Train image model on processed data"""
    
    # Setup logging
    logger.add("logs/training_image.log", rotation="10 MB")
    logger.info("Starting image model training")
    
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
        
        # Check for vision features
        vision_cols = [col for col in df.columns if 'vision_path' in col or 'chart_path' in col]
        logger.info(f"Found vision columns: {vision_cols}")
        
        if not vision_cols:
            logger.error("No vision/chart path columns found in the dataset")
            return
        
        vision_col = vision_cols[0]
        
        # Check available images
        valid_images = df[vision_col].notna() & (df[vision_col] != '')
        logger.info(f"Found {valid_images.sum()} valid image paths out of {len(df)} total samples")
        
        if valid_images.sum() == 0:
            logger.error("No valid image paths found")
            return
        
        # Show sample image paths
        sample_paths = df[valid_images][vision_col].head(3).tolist()
        logger.info(f"Sample image paths: {sample_paths}")
        
        # Check if image files actually exist
        existing_images = 0
        for img_path in sample_paths:
            if Path(img_path).exists():
                existing_images += 1
                logger.info(f"  ✓ {img_path}")
            else:
                logger.warning(f"  ✗ {img_path} (not found)")
        
        if existing_images == 0:
            logger.error("No image files found on disk")
            return
        
        # Use existing target variable
        if 'price_up' in df.columns:
            target_col = 'price_up'
            logger.info(f"Using existing target variable: {target_col}")
            
            # Filter to valid images only
            df_valid = df[valid_images].copy()
            up_days = df_valid[target_col].sum()
            down_days = (1-df_valid[target_col]).sum()
            logger.info(f"Target distribution (valid images) - Up days: {up_days}, Down days: {down_days}")
        else:
            logger.error("Target variable 'price_up' not found")
            return
        
        # Initialize and train ResNet18 model
        model = ResNet18ImageModel(num_classes=2, random_state=42)
        
        # Train model with small parameters due to limited data
        logger.info("Training ResNet18 image model...")
        logger.info("Using reduced parameters due to small dataset size")
        
        metrics = model.train(
            df, 
            target_col=target_col, 
            test_size=0.3, 
            batch_size=4,  # Small batch size
            num_epochs=5,   # Few epochs
            learning_rate=0.001
        )
        
        # Log results
        logger.info("Training completed!")
        logger.info(f"Metrics: {metrics}")
        
        # Save model
        model_dir = model.save_model("models/artifacts/image")
        logger.info(f"Model saved to: {model_dir}")
        
        # Test loading model
        logger.info("Testing model loading...")
        test_model = ResNet18ImageModel()
        test_model.load_model(model_dir)
        logger.info("Model loaded successfully!")
        
        logger.info("Image model training completed successfully")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
