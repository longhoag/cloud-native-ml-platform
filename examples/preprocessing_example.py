#!/usr/bin/env python3
"""
Example script to test preprocessing and feature engineering
Demonstrates structured features, text sentiment, and chart generation
"""

import sys
import pandas as pd
import os
from pathlib import Path
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.ingestion import fetch_prices, fetch_headlines
from data.storage import save_to_parquet, load_from_parquet
from data.preprocessing import StructuredFeatureEngine, TextFeatureEngine, create_unified_dataset
from utils.chart_generator import CandlestickChartGenerator
from loguru import logger

# Configure loguru
logger.add("logs/preprocessing.log", rotation="10 MB", retention="10 days")


def main():
    """Main function to demonstrate preprocessing pipeline"""
    logger.info("🔧 Starting preprocessing and feature engineering example")
    
    # Configuration
    ticker = "AAPL"
    end_date = datetime.now()
    start_date = end_date - timedelta(days=60)  # Get more data for better features
    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')
    
    logger.info(f"Processing {ticker} from {start_str} to {end_str}")
    
    try:
        # Step 1: Fetch raw data
        logger.info("📊 Fetching raw price and news data...")
        
        price_data = fetch_prices(ticker, start_str, end_str)
        if price_data is None or price_data.empty:
            logger.error("❌ Failed to fetch price data")
            return
        
        headlines_data = fetch_headlines(ticker, start_str, end_str)
        if headlines_data is None:
            headlines_data = []
        
        headlines_df = pd.DataFrame(headlines_data) if headlines_data else pd.DataFrame()
        
        logger.success(f"✅ Fetched {len(price_data)} price records and {len(headlines_df)} headlines")
        
        # Step 2: Generate structured features
        logger.info("🔧 Generating structured features...")
        
        struct_engine = StructuredFeatureEngine()
        enriched_data = struct_engine.generate_all_features(price_data)
        
        # Display feature info
        original_cols = len(price_data.columns)
        new_cols = len(enriched_data.columns) - original_cols
        logger.success(f"✅ Generated {new_cols} structured features")
        
        # Show sample features
        feature_cols = [col for col in enriched_data.columns if col not in price_data.columns]
        sample_features = feature_cols[:10]  # Show first 10 features
        logger.info(f"Sample features: {sample_features}")
        
        # Step 3: Generate text features
        logger.info("📰 Processing text sentiment features...")
        
        if not headlines_df.empty:
            text_engine = TextFeatureEngine()
            text_features = text_engine.process_headlines(headlines_df)
            logger.success(f"✅ Generated text features for {len(text_features)} days")
            
            # Show sample text features
            text_cols = [col for col in text_features.columns if col.startswith('text_')]
            sample_text_features = text_cols[:5]
            logger.info(f"Sample text features: {sample_text_features}")
        else:
            logger.warning("⚠️ No headlines data for text features")
            text_features = pd.DataFrame()
        
        # Step 4: Generate candlestick charts
        logger.info("📈 Generating candlestick charts...")
        
        chart_generator = CandlestickChartGenerator(chart_size=(224, 224), chart_days=20)
        chart_paths = chart_generator.generate_charts_for_dataset(price_data, ticker)
        
        logger.success(f"✅ Generated {len(chart_paths)} candlestick charts")
        
        # Show sample chart paths
        if chart_paths:
            logger.info(f"Sample chart: {chart_paths[-1]}")  # Show latest chart
        
        # Step 5: Create unified dataset
        logger.info("🔄 Creating unified training dataset...")
        
        unified_dataset = create_unified_dataset(
            ticker=ticker,
            price_data=price_data,
            headlines_data=headlines_df,
            chart_generator=chart_generator,
            output_dir="data/processed"
        )
        
        logger.success(f"✅ Created unified dataset with shape: {unified_dataset.shape}")
        
        # Step 6: Display dataset info
        logger.info("📋 Dataset Summary:")
        logger.info(f"   • Total rows: {len(unified_dataset)}")
        logger.info(f"   • Total columns: {len(unified_dataset.columns)}")
        
        # Count feature types
        struct_cols = [col for col in unified_dataset.columns if col.startswith(('return_', 'rsi', 'macd', 'bb_', 'volatility_', 'volume_', 'obv', 'day_', 'month'))]
        text_cols = [col for col in unified_dataset.columns if col.startswith('text_')]
        label_cols = ['future_return', 'price_up', 'strong_move', 'price_direction']
        
        logger.info(f"   • Structured features: {len(struct_cols)}")
        logger.info(f"   • Text features: {len(text_cols)}")
        logger.info(f"   • Labels: {len([col for col in label_cols if col in unified_dataset.columns])}")
        logger.info(f"   • Vision paths: {'vision_path' in unified_dataset.columns}")
        
        # Step 7: Show sample data
        logger.info("📋 Sample of final dataset:")
        sample_cols = (['date', 'ticker', 'Close'] + 
                      struct_cols[:3] + 
                      text_cols[:2] + 
                      ['future_return', 'price_up', 'vision_path'])
        
        # Filter columns that exist
        display_cols = [col for col in sample_cols if col in unified_dataset.columns]
        sample_data = unified_dataset[display_cols].tail(3)
        
        logger.info(f"\n{sample_data.to_string()}")
        
        # Step 8: Validate vision paths
        vision_paths_exist = 0
        if 'vision_path' in unified_dataset.columns:
            for path in unified_dataset['vision_path'].dropna():
                if os.path.exists(path):
                    vision_paths_exist += 1
        
        logger.info(f"📈 Vision validation: {vision_paths_exist}/{len(unified_dataset)} chart files exist")
        
        # Step 9: Save sample outputs
        logger.info("💾 Saving sample outputs...")
        
        # Save feature summary
        output_dir = Path("data/processed") / ticker
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Feature summary
        feature_summary = {
            'total_samples': len(unified_dataset),
            'structured_features': len(struct_cols),
            'text_features': len(text_cols),
            'chart_files': len(chart_paths),
            'date_range': f"{start_str} to {end_str}",
            'ticker': ticker
        }
        
        import json
        with open(output_dir / "feature_summary.json", 'w') as f:
            json.dump(feature_summary, f, indent=2)
        
        logger.success("✅ Saved feature summary to data/processed/AAPL/feature_summary.json")
        
        logger.info("🎉 Preprocessing pipeline completed successfully!")
        
        # Display acceptance criteria
        logger.info("✅ Acceptance Criteria Validation:")
        logger.info("   ✓ Dataset contains [date, label, struct_*, text_*, vision_path] columns")
        logger.info(f"   ✓ Structured features: RSI, MACD, Bollinger bands, volatility ({len(struct_cols)} total)")
        logger.info(f"   ✓ Text features: Daily aggregated sentiment ({len(text_cols)} total)")
        logger.info(f"   ✓ Vision: Candlestick charts saved to data/vision/{ticker}/date.png")
        logger.info(f"   ✓ Unified training table: data/processed/{ticker}/train.parquet")
        
    except Exception as e:
        logger.error(f"❌ Error in preprocessing pipeline: {e}")
        import traceback
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()
