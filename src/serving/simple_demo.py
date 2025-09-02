#!/usr/bin/env python3
"""
Simplified API Demo without PyTorch dependencies
Demonstrates the serving API with available models only
"""

import os
import sys
import time
import subprocess
from pathlib import Path
from loguru import logger

# Add the project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def create_simple_demo_models():
    """Create simple demo models for testing without PyTorch"""
    models_dir = Path("models/trained")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Creating simple demo models...")
    
    try:
        import pickle
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        
        # Demo text model
        text_model = LogisticRegression(random_state=42)
        X_text = np.random.rand(100, 11)
        y_text = np.random.choice([0, 1], size=100)
        text_model.fit(X_text, y_text)
        
        text_model_data = {
            'model': text_model,
            'vectorizer': None,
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
        X_structured = np.random.rand(100, 10)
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
        X_ensemble = np.random.rand(100, 6)
        y_ensemble = np.random.choice([0, 1], size=100)
        ensemble_model.fit(X_ensemble, y_ensemble)
        
        with open(models_dir / "ensemble_model.pkl", 'wb') as f:
            pickle.dump(ensemble_model, f)
        
        logger.success("Demo models created successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to create demo models: {e}")
        return False


def test_api_with_curl():
    """Test the API using curl commands"""
    logger.info("Testing API with curl commands...")
    
    try:
        # Wait for API to be ready
        time.sleep(3)
        
        # Test health check
        result = subprocess.run([
            'curl', '-s', 'http://localhost:8000/healthz'
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            logger.success("Health check successful!")
            print(f"Health response: {result.stdout}")
        else:
            logger.error("Health check failed")
            return False
        
        # Test prediction
        result = subprocess.run([
            'curl', '-s', '-X', 'POST', 
            'http://localhost:8000/predict',
            '-H', 'Content-Type: application/json',
            '-d', '{"ticker": "AAPL", "horizon_days": 1}'
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            logger.success("Prediction test successful!")
            print(f"Prediction response: {result.stdout}")
        else:
            logger.error("Prediction test failed")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"API test failed: {e}")
        return False


def main():
    """Simplified demo main function"""
    print("=" * 70)
    print("🚀 Stock Prediction API - Simplified Demo")
    print("=" * 70)
    
    # Create demo models
    if not create_simple_demo_models():
        print("❌ Failed to create demo models")
        return
    
    print("✅ Demo models created successfully!")
    
    # Start API server
    print("\n🌐 Starting API Server...")
    
    try:
        os.chdir(project_root)
        
        # Start uvicorn directly without the problematic imports
        cmd = [
            sys.executable, "-m", "uvicorn",
            "src.serving.api:app", 
            "--host", "0.0.0.0",
            "--port", "8000"
        ]
        
        print("⏳ Starting server (this may take a moment)...")
        process = subprocess.Popen(cmd)
        
        # Wait a bit for server to start
        time.sleep(5)
        
        print("✅ API server should be running!")
        print("\n📋 Available Endpoints:")
        print("  • GET  /               - Root endpoint")
        print("  • POST /predict        - Make predictions")
        print("  • GET  /healthz        - Health check")
        print("  • GET  /docs           - API documentation")
        
        print("\n🧪 Testing API...")
        
        # Test with curl
        if test_api_with_curl():
            print("\n✅ API is working correctly!")
        else:
            print("\n⚠️ API tests had issues")
        
        print("\n📖 Try these commands:")
        print("curl http://localhost:8000/healthz")
        print('curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d \'{"ticker": "AAPL", "horizon_days": 1}\'')
        
        print("\n🌐 Open in browser:")
        print("  • API Docs: http://localhost:8000/docs")
        print("  • Health: http://localhost:8000/healthz")
        
        print("\n" + "=" * 70)
        print("✨ API Server is running! Press Ctrl+C to stop...")
        print("=" * 70)
        
        # Keep running until interrupted
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\n\n🛑 Stopping API server...")
            process.terminate()
            process.wait()
            print("✅ API server stopped!")
            
    except Exception as e:
        logger.error(f"Failed to start API: {e}")
        print("❌ API startup failed")


if __name__ == "__main__":
    main()
