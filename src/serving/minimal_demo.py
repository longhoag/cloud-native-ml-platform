#!/usr/bin/env python3
"""
Minimal working API demo
Shows the serving API functionality with basic models
"""

import sys
import time
import requests
import json
from pathlib import Path
from loguru import logger

# Add the project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def create_minimal_models():
    """Create minimal model files for demo"""
    models_dir = Path("models/trained")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        import pickle
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        
        # Create simple text model
        model = LogisticRegression(random_state=42)
        X = np.random.rand(50, 11)
        y = np.random.choice([0, 1], size=50)
        model.fit(X, y)
        
        model_data = {
            'model': model,
            'vectorizer': None,
            'feature_names': [f'feature_{i}' for i in range(11)]
        }
        
        with open(models_dir / "text_model.pkl", 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.success("Minimal demo model created!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to create model: {e}")
        return False


def test_api_endpoints():
    """Test the API endpoints"""
    base_url = "http://localhost:8000"
    
    # Wait for server to start
    for i in range(10):
        try:
            response = requests.get(f"{base_url}/", timeout=2)
            if response.status_code == 200:
                logger.success("API is responding!")
                break
        except:
            if i < 9:
                time.sleep(1)
                continue
            logger.error("API not responding after 10 attempts")
            return False
    
    # Test endpoints
    tests = []
    
    # 1. Root endpoint
    try:
        response = requests.get(f"{base_url}/")
        tests.append(("Root", response.status_code == 200, response.json()))
    except Exception as e:
        tests.append(("Root", False, str(e)))
    
    # 2. Health check
    try:
        response = requests.get(f"{base_url}/healthz")
        tests.append(("Health", response.status_code == 200, response.json()))
    except Exception as e:
        tests.append(("Health", False, str(e)))
    
    # 3. Prediction
    try:
        payload = {"ticker": "AAPL", "horizon_days": 1}
        response = requests.post(f"{base_url}/predict", json=payload)
        tests.append(("Prediction", response.status_code == 200, response.json()))
    except Exception as e:
        tests.append(("Prediction", False, str(e)))
    
    # Print results
    print("\n" + "=" * 60)
    print("🧪 API TEST RESULTS")
    print("=" * 60)
    
    for test_name, success, result in tests:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if success and isinstance(result, dict):
            if test_name == "Prediction":
                pred = result.get('prediction', 'N/A')
                conf = result.get('confidence', 0)
                print(f"     → Prediction: {pred} (confidence: {conf:.3f})")
            elif test_name == "Health":
                status_val = result.get('status', 'N/A')
                models = result.get('models_loaded', {})
                print(f"     → Status: {status_val}")
                print(f"     → Models: {models}")
        elif not success:
            print(f"     → Error: {result}")
    
    return all(test[1] for test in tests)


def main():
    """Main demo function"""
    print("=" * 60)
    print("🚀 Minimal API Demo")
    print("=" * 60)
    
    # Create models
    if not create_minimal_models():
        print("❌ Could not create demo models")
        return
    
    print("✅ Demo models ready")
    
    # Instructions for user
    print("\n📋 Manual API Testing:")
    print("1. Start the API server in another terminal:")
    print("   poetry run uvicorn src.serving.api:app --reload")
    print("\n2. Then run this test:")
    print("   poetry run python src/serving/minimal_demo.py test")
    print("\n3. Or test manually:")
    print("   curl http://localhost:8000/healthz")
    print('   curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d \'{"ticker": "AAPL", "horizon_days": 1}\'')
    
    # Check if user wants to test running API
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        print("\n🧪 Testing running API...")
        success = test_api_endpoints()
        
        if success:
            print("\n🎉 All tests passed! API is working correctly!")
        else:
            print("\n⚠️ Some tests failed. Check if API is running.")
    
    print("\n📖 API Documentation: http://localhost:8000/docs")
    print("🔍 Health Check: http://localhost:8000/healthz")


if __name__ == "__main__":
    main()
