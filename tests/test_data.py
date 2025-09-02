"""
Tests for data processing modules
"""

import unittest
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.ingestion import MarketDataIngestion, NewsDataIngestion
from data.preprocessing import StructuredDataPreprocessor, TextPreprocessor
from data.storage import S3Connector, BigQueryConnector

class TestDataIngestion(unittest.TestCase):
    """Test data ingestion modules"""
    
    def setUp(self):
        self.market_ingestion = MarketDataIngestion()
        self.news_ingestion = NewsDataIngestion()
    
    def test_market_data_ingestion_init(self):
        """Test market data ingestion initialization"""
        self.assertIsNotNone(self.market_ingestion)
    
    def test_news_data_ingestion_init(self):
        """Test news data ingestion initialization"""
        self.assertIsNotNone(self.news_ingestion)

class TestDataPreprocessing(unittest.TestCase):
    """Test data preprocessing modules"""
    
    def setUp(self):
        self.structured_preprocessor = StructuredDataPreprocessor()
        self.text_preprocessor = TextPreprocessor()
    
    def test_structured_preprocessor_init(self):
        """Test structured data preprocessor initialization"""
        self.assertIsNotNone(self.structured_preprocessor)
    
    def test_text_preprocessor_init(self):
        """Test text preprocessor initialization"""
        self.assertIsNotNone(self.text_preprocessor)

class TestDataStorage(unittest.TestCase):
    """Test data storage connectors"""
    
    def setUp(self):
        self.s3_connector = S3Connector()
        self.bigquery_connector = BigQueryConnector()
    
    def test_s3_connector_init(self):
        """Test S3 connector initialization"""
        self.assertIsNotNone(self.s3_connector)
        self.assertIsNone(self.s3_connector.bucket_name)
    
    def test_bigquery_connector_init(self):
        """Test BigQuery connector initialization"""
        self.assertIsNotNone(self.bigquery_connector)
        self.assertIsNone(self.bigquery_connector.project_id)

if __name__ == '__main__':
    unittest.main()
