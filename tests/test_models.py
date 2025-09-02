"""
Tests for ML models
"""

import unittest
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.structured_model import XGBoostModel, RandomForestModel
from models.text_model import BERTSentimentModel
from models.image_model import ResNetModel
from models.ensemble import EnsembleModel

class TestStructuredModels(unittest.TestCase):
    """Test structured data models"""
    
    def setUp(self):
        self.xgb_model = XGBoostModel()
        self.rf_model = RandomForestModel()
    
    def test_xgboost_initialization(self):
        """Test XGBoost model initialization"""
        self.assertIsNotNone(self.xgb_model)
        self.assertIsNone(self.xgb_model.model)
    
    def test_random_forest_initialization(self):
        """Test Random Forest model initialization"""
        self.assertIsNotNone(self.rf_model)
        self.assertIsNone(self.rf_model.model)

class TestTextModels(unittest.TestCase):
    """Test text models"""
    
    def setUp(self):
        self.bert_model = BERTSentimentModel()
    
    def test_bert_initialization(self):
        """Test BERT model initialization"""
        self.assertIsNotNone(self.bert_model)
        self.assertIsNone(self.bert_model.model)
        self.assertIsNone(self.bert_model.tokenizer)

class TestImageModels(unittest.TestCase):
    """Test image models"""
    
    def setUp(self):
        self.resnet_model = ResNetModel()
    
    def test_resnet_initialization(self):
        """Test ResNet model initialization"""
        self.assertIsNotNone(self.resnet_model)
        self.assertIsNone(self.resnet_model.model)

class TestEnsembleModels(unittest.TestCase):
    """Test ensemble models"""
    
    def setUp(self):
        self.ensemble_model = EnsembleModel()
    
    def test_ensemble_initialization(self):
        """Test ensemble model initialization"""
        self.assertIsNotNone(self.ensemble_model)
        self.assertIsNone(self.ensemble_model.fusion_model)

if __name__ == '__main__':
    unittest.main()
