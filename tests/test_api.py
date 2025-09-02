"""
Tests for API endpoints
"""

import unittest
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from serving.api import app

class TestAPI(unittest.TestCase):
    """Test API endpoints"""
    
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True
    
    def test_root_endpoint(self):
        """Test root endpoint"""
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn('message', data)
    
    def test_health_endpoint(self):
        """Test health check endpoint"""
        response = self.app.get('/health')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['status'], 'healthy')
    
    def test_predict_endpoint(self):
        """Test prediction endpoint"""
        response = self.app.post('/predict')
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn('prediction', data)
        self.assertIn('confidence', data)

if __name__ == '__main__':
    unittest.main()
