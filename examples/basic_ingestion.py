#!/usr/bin/env python3
"""
Example usage of the data ingestion and storage functionality with Poetry
Run with: poetry run python examples/basic_ingestion.py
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
from loguru import logger

# Configure loguru
logger.add("logs/ingestion.log", rotation="10 MB", retention="10 days")


def main():
    """Main function to demonstrate data ingestion"""
    logger.info("🚀 Starting data ingestion example")
    
    # Configuration
    ticker = "AAPL"
    end_date = datetime.now()
    start_date = end_date - timedelta(days=7)  # Last 7 days
    
    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')
    
    logger.info(f"Fetching data for {ticker} from {start_str} to {end_str}")
    
    # Create data directory
    Path("data").mkdir(exist_ok=True)
    
    # Fetch and save price data
    try:
        logger.info("📊 Fetching price data...")
        price_data = fetch_prices(ticker, start_str, end_str)
        
        if not price_data.empty:
            price_file = f"data/{ticker}_prices_{start_str}_to_{end_str}.parquet"
            csv_file = f"data/{ticker}_prices_{start_str}_to_{end_str}.csv"
            
            if save_to_parquet(price_data, price_file):
                logger.success(f"✅ Saved {len(price_data)} price records to {price_file}")
                loaded_data = load_from_parquet(price_file)
            else:
                logger.info("📝 Falling back to CSV format")
                os.makedirs("data", exist_ok=True)
                price_data.to_csv(csv_file, index=False)
                logger.success(f"✅ Saved {len(price_data)} price records to {csv_file}")
                loaded_data = pd.read_csv(csv_file)
                
            if not loaded_data.empty:
                logger.success(f"✅ Successfully loaded {len(loaded_data)} records")
                logger.info(f"Latest close price: ${loaded_data['Close'].iloc[-1]:.2f}")
            else:
                logger.error("❌ Failed to load price data")
        else:
            logger.warning("⚠️ No price data received")
            
    except Exception as e:
        logger.error(f"❌ Error with price data: {e}")
    
    # Fetch and save headlines
    try:
        logger.info("📰 Fetching headlines...")
        headlines = fetch_headlines(ticker, start_str, end_str)
        
        if headlines:
            headlines_df = pd.DataFrame(headlines)
            
            headlines_file = f"data/{ticker}_headlines_{start_str}_to_{end_str}.parquet"
            csv_headlines_file = f"data/{ticker}_headlines_{start_str}_to_{end_str}.csv"
            
            if save_to_parquet(headlines_df, headlines_file):
                logger.success(f"✅ Saved {len(headlines)} headlines to {headlines_file}")
                loaded_headlines = load_from_parquet(headlines_file)
            else:
                logger.info("📝 Falling back to CSV format for headlines")
                os.makedirs("data", exist_ok=True)
                headlines_df.to_csv(csv_headlines_file, index=False)
                logger.success(f"✅ Saved {len(headlines)} headlines to {csv_headlines_file}")
                loaded_headlines = pd.read_csv(csv_headlines_file)
                
            if not loaded_headlines.empty:
                logger.success(f"✅ Successfully loaded {len(loaded_headlines)} headlines")
                logger.info(f"Sample headline: {loaded_headlines['title'].iloc[0]}")
            else:
                logger.error("❌ Failed to load headlines")
        else:
            logger.warning("⚠️ No headlines received")
            
    except Exception as e:
        logger.error(f"❌ Error with headlines: {e}")
    
    logger.info("🎉 Data ingestion example completed!")


if __name__ == "__main__":
    main()
