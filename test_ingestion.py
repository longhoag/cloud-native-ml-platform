#!/usr/bin/env python3
"""
Test script for data ingestion and storage functionality
"""

import sys
import os
import pandas as pd
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data.ingestion import fetch_prices, fetch_headlines
from data.storage import save_to_parquet, load_from_parquet


def test_data_ingestion():
    """Test data ingestion functionality"""
    print("🧪 Testing Data Ingestion & Storage")
    print("=" * 50)
    
    # Test parameters
    ticker = "AAPL"
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')
    
    print(f"📊 Testing price data for {ticker} ({start_str} to {end_str})")
    
    # Test price data fetching
    try:
        price_data = fetch_prices(ticker, start_str, end_str)
        if not price_data.empty:
            print(f"✅ Successfully fetched {len(price_data)} price records")
            print(f"📈 Latest close price: ${price_data['Close'].iloc[-1]:.2f}")
            
            # Test saving to parquet
            price_file = f"data/{ticker}_prices.parquet"
            if save_to_parquet(price_data, price_file):
                print(f"✅ Saved price data to {price_file}")
                
                # Test loading from parquet
                loaded_data = load_from_parquet(price_file)
                if not loaded_data.empty and len(loaded_data) == len(price_data):
                    print(f"✅ Successfully loaded {len(loaded_data)} records from parquet")
                else:
                    print("❌ Error loading price data from parquet")
            else:
                print("❌ Error saving price data to parquet")
        else:
            print("❌ No price data fetched")
    except Exception as e:
        print(f"❌ Error fetching price data: {str(e)}")
    
    print("\n📰 Testing headline data")
    
    # Test headline data fetching
    try:
        headlines = fetch_headlines(ticker, start_str, end_str)
        if headlines:
            print(f"✅ Successfully fetched {len(headlines)} headlines")
            print(f"📝 Sample headline: {headlines[0]['title']}")
            
            # Convert to DataFrame for parquet testing
            headlines_df = pd.DataFrame(headlines)
            
            # Test saving headlines to parquet
            headlines_file = f"data/{ticker}_headlines.parquet"
            if save_to_parquet(headlines_df, headlines_file):
                print(f"✅ Saved headlines to {headlines_file}")
                
                # Test loading headlines from parquet
                loaded_headlines = load_from_parquet(headlines_file)
                if not loaded_headlines.empty and len(loaded_headlines) == len(headlines_df):
                    print(f"✅ Successfully loaded {len(loaded_headlines)} headlines from parquet")
                else:
                    print("❌ Error loading headlines from parquet")
            else:
                print("❌ Error saving headlines to parquet")
        else:
            print("❌ No headlines fetched")
    except Exception as e:
        print(f"❌ Error fetching headlines: {str(e)}")
    
    print("\n🎉 Data ingestion and storage test completed!")


if __name__ == "__main__":
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    # Run the test
    test_data_ingestion()
