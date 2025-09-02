#!/usr/bin/env python3
"""
Serving API demonstration script
Shows the complete API functionality with model loading and inference
"""

import os
import sys
import time
import subprocess
import signal
from pathlib import Path
from loguru import logger

# Add the project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.serving.predictor import StockPredictor
from src.utils.monitoring import ModelMonitor


def create_demo_models():
    """Create demo model files for testing"""
    models_dir = Path("models/trained")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Creating demo model files...")
    
    # Create a simple demo model structure for testing
    try:
        import pickle
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        # Demo text model
        text_model = LogisticRegression(random_state=42)
        vectorizer = TfidfVectorizer(max_features=100)
        
        # Fit with dummy data
        X_text = np.random.rand(100, 11)  # 11 features to match text feature structure
        y_text = np.random.choice([0, 1], size=100)
        text_model.fit(X_text, y_text)
        
        text_model_data = {
            'model': text_model,
            'vectorizer': vectorizer,
            'feature_names': [
                'text_negative_mean', 'text_negative_std', 'text_negative_count',
                'text_neutral_mean', 'text_neutral_std', 'text_positive_mean',
                'text_positive_std', 'text_compound_mean', 'text_compound_std',
                'text_compound_min', 'text_compound_max'
            ]
        }
        
        with open(models_dir / "text_model.pkl", 'wb') as f:
            pickle.dump(text_model_data, f)
        
        # Demo structured model
        structured_model = RandomForestClassifier(n_estimators=10, random_state=42)
        X_structured = np.random.rand(100, 10)  # 10 features for structured data
        y_structured = np.random.choice([0, 1], size=100)
        structured_model.fit(X_structured, y_structured)
        
        structured_model_data = {
            'model': structured_model,
            'feature_names': [
                'open', 'high', 'low', 'close', 'volume',
                'rsi', 'macd', 'bb_upper', 'bb_lower', 'sma_20'
            ]
        }
        
        with open(models_dir / "xgboost_model.pkl", 'wb') as f:
            pickle.dump(structured_model_data, f)
        
        # Demo ensemble model
        ensemble_model = LogisticRegression(random_state=42)
        X_ensemble = np.random.rand(100, 6)  # 6 features (3 models * 2 values each)
        y_ensemble = np.random.choice([0, 1], size=100)
        ensemble_model.fit(X_ensemble, y_ensemble)
        
        with open(models_dir / "ensemble_model.pkl", 'wb') as f:
            pickle.dump(ensemble_model, f)
        
        logger.success("Demo models created successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to create demo models: {e}")
        return False


def test_predictor_directly():
    """Test the predictor directly before starting the API"""
    logger.info("Testing predictor functionality...")
    
    try:
        predictor = StockPredictor()
        models_loaded = predictor.load_models()
        
        if not models_loaded:
            logger.warning("No models loaded - creating demo models...")
            if create_demo_models():
                models_loaded = predictor.load_models()
        
        if models_loaded:
            logger.success("Models loaded successfully!")
            
            # Test prediction
            result = predictor.predict("AAPL", 1)
            logger.info(f"Test prediction result: {result}")
            
            # Test health status
            health = predictor.get_health_status()
            logger.info(f"Predictor health: {health}")
            
            return True
        else:
            logger.error("Could not load models")
            return False
            
    except Exception as e:
        logger.error(f"Predictor test failed: {e}")
        return False


def start_api_server():
    """Start the FastAPI server"""
    logger.info("Starting FastAPI server...")
    
    try:
        # Ensure we're in the right directory
        os.chdir(project_root)
        
        # Start the server
        cmd = [
            sys.executable, "-m", "uvicorn",
            "src.serving.api:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload"
        ]
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        logger.info("API server started! Access it at: http://localhost:8000")
        logger.info("API documentation: http://localhost:8000/docs")
        logger.info("Health check: http://localhost:8000/healthz")
        
        return process
        
    except Exception as e:
        logger.error(f"Failed to start API server: {e}")
        return None


def main():
    """Main demonstration function"""
    print("=" * 70)
    print("🚀 Stock Prediction API - Serving Demonstration")
    print("=" * 70)
    
    # Setup logging
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Test predictor functionality
    print("\n📊 Testing Predictor Components...")
    predictor_ok = test_predictor_directly()
    
    if not predictor_ok:
        print("❌ Predictor test failed - cannot proceed with API demo")
        return
    
    print("✅ Predictor components working correctly!")
    
    # Start API server
    print("\n🌐 Starting API Server...")
    api_process = start_api_server()
    
    if not api_process:
        print("❌ Failed to start API server")
        return
    
    try:
        # Wait for server to start
        print("⏳ Waiting for server to start...")
        time.sleep(5)
        
        # Check if server is running
        import requests
        try:
            response = requests.get("http://localhost:8000/healthz", timeout=10)
            if response.status_code == 200:
                print("✅ API server is running successfully!")
                print("\n📋 Available Endpoints:")
                print("  • GET  /               - Root endpoint")
                print("  • POST /predict        - Make predictions")
                print("  • GET  /healthz        - Health check") 
                print("  • GET  /health/detailed - Detailed health")
                print("  • GET  /metrics        - Performance metrics")
                print("  • GET  /docs           - API documentation")
                
                # Test basic functionality
                print("\n🧪 Testing Basic Functionality...")
                
                # Test prediction
                payload = {"ticker": "AAPL", "horizon_days": 1}
                response = requests.post("http://localhost:8000/predict", json=payload)
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"✅ Prediction test successful:")
                    print(f"   Ticker: {result['ticker']}")
                    print(f"   Prediction: {result['prediction']}")
                    print(f"   Confidence: {result['confidence']:.3f}")
                    print(f"   Response time: {result['metadata']['prediction_time_ms']:.2f}ms")
                    print(f"   Models used: {result['metadata']['models_used']}")
                else:
                    print(f"⚠️ Prediction test failed: {response.status_code}")
                
                # Show additional examples
                print("\n📈 Example API Calls:")
                print("curl -X POST http://localhost:8000/predict \\")
                print('  -H "Content-Type: application/json" \\')
                print('  -d \'{"ticker": "AAPL", "horizon_days": 1}\'')
                print()
                print("curl http://localhost:8000/healthz")
                print("curl http://localhost:8000/metrics")
                
                print("\n🎯 Running Test Suite...")
                print("You can run the comprehensive test suite with:")
                print("poetry run python src/serving/test_api.py")
                
                print("\n🔍 Monitoring:")
                print("  • Logs: Check the logs/ directory")
                print("  • Metrics: GET /metrics endpoint")
                print("  • Health: GET /health/detailed endpoint")
                
                print("\n🐳 Docker Deployment:")
                print("  • Basic: docker-compose up api redis")
                print("  • With monitoring: docker-compose --profile monitoring up")
                print("  • Production: docker-compose --profile production up")
                
                print("\n" + "=" * 70)
                print("✨ API Server is running! Press Ctrl+C to stop...")
                print("=" * 70)
                
                # Keep server running until interrupted
                try:
                    api_process.wait()
                except KeyboardInterrupt:
                    print("\n\n🛑 Stopping API server...")
                    api_process.terminate()
                    api_process.wait()
                    print("✅ API server stopped successfully!")
                    
            else:
                print(f"❌ Server health check failed: {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            print(f"❌ Cannot connect to API server: {e}")
            
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping API server...")
        api_process.terminate()
        api_process.wait()
        print("✅ API server stopped successfully!")
    
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        if api_process:
            api_process.terminate()


if __name__ == "__main__":
    main()
