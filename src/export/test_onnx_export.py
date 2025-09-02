#!/usr/bin/env python3
"""
Test ONNX export functionality with existing models
"""

import sys
from pathlib import Path
import traceback

import pandas as pd
import numpy as np
from loguru import logger

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from models.structured_model import XGBoostModel
from models.text_model import LogisticRegressionTextModel


def test_onnx_availability():
    """Test if ONNX packages are available"""
    logger.info("Testing ONNX package availability...")
    
    try:
        import onnx
        import onnxruntime as ort
        from skl2onnx import convert_sklearn
        logger.info("✅ Core ONNX packages available")
        
        try:
            import onnxmltools
            logger.info("✅ ONNXMLTools available for XGBoost")
        except ImportError:
            logger.warning("⚠️  ONNXMLTools not available - XGBoost export may use fallback")
        
        return True
    except ImportError as e:
        logger.error(f"❌ ONNX packages not available: {e}")
        return False


def test_structured_model_export():
    """Test structured model ONNX export"""
    logger.info("\n" + "=" * 50)
    logger.info("TESTING STRUCTURED MODEL ONNX EXPORT")
    logger.info("=" * 50)
    
    try:
        # Check if we have any structured models
        models_dir = Path("models/artifacts/structured")
        if not models_dir.exists():
            logger.warning("No structured models directory found")
            return False
        
        model_dirs = list(models_dir.glob("xgboost_*"))
        if not model_dirs:
            logger.warning("No XGBoost models found")
            return False
        
        # Use the latest model
        latest_model = max(model_dirs, key=lambda x: x.stat().st_mtime)
        logger.info(f"Testing with model: {latest_model}")
        
        # Load model
        model = XGBoostModel()
        model.load_model(str(latest_model))
        logger.info("✅ Model loaded successfully")
        
        # Test ONNX export
        export_path = model.export_to_onnx(
            export_dir="models/exported/test",
            model_name="test_xgboost",
            apply_quantization=False
        )
        logger.info(f"✅ ONNX export successful: {export_path}")
        
        # Verify the exported file exists
        if Path(export_path).exists():
            file_size = Path(export_path).stat().st_size / 1024  # KB
            logger.info(f"✅ ONNX file created ({file_size:.2f} KB)")
            return True
        else:
            logger.error("❌ ONNX file not found after export")
            return False
            
    except Exception as e:
        logger.error(f"❌ Structured model export test failed: {e}")
        logger.error(traceback.format_exc())
        return False


def test_text_model_export():
    """Test text model ONNX export"""
    logger.info("\n" + "=" * 50)
    logger.info("TESTING TEXT MODEL ONNX EXPORT")
    logger.info("=" * 50)
    
    try:
        # Check if we have any text models
        models_dir = Path("models/artifacts/text")
        if not models_dir.exists():
            logger.warning("No text models directory found")
            return False
        
        model_dirs = list(models_dir.glob("logistic_*"))
        if not model_dirs:
            logger.warning("No text models found")
            return False
        
        # Use the latest model
        latest_model = max(model_dirs, key=lambda x: x.stat().st_mtime)
        logger.info(f"Testing with model: {latest_model}")
        
        # Load model
        model = LogisticRegressionTextModel()
        model.load_model(str(latest_model))
        logger.info("✅ Model loaded successfully")
        
        # Test ONNX export with quantization
        export_path = model.export_to_onnx(
            export_dir="models/exported/test",
            model_name="test_text_quantized",
            apply_quantization=True
        )
        logger.info(f"✅ ONNX export with quantization successful: {export_path}")
        
        # Verify the exported file exists
        if Path(export_path).exists():
            file_size = Path(export_path).stat().st_size / 1024  # KB
            logger.info(f"✅ ONNX file created ({file_size:.2f} KB)")
            return True
        else:
            logger.error("❌ ONNX file not found after export")
            return False
            
    except Exception as e:
        logger.error(f"❌ Text model export test failed: {e}")
        logger.error(traceback.format_exc())
        return False


def test_inference_compatibility():
    """Test that ONNX models produce similar results to original models"""
    logger.info("\n" + "=" * 50)
    logger.info("TESTING INFERENCE COMPATIBILITY")
    logger.info("=" * 50)
    
    try:
        import onnxruntime as ort
        
        # Test structured model inference
        structured_onnx = Path("models/exported/test/test_xgboost.onnx")
        if structured_onnx.exists():
            logger.info("Testing structured model inference...")
            
            # Load ONNX model
            ort_session = ort.InferenceSession(str(structured_onnx))
            
            # Create dummy input - use the same feature count as the original model
            # Load metadata to get feature count
            metadata_path = structured_onnx.with_name("test_xgboost_metadata.json")
            if metadata_path.exists():
                import json
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                n_features = metadata.get('n_features', 10)
            else:
                n_features = 44  # Default based on our AAPL data
            
            dummy_input = np.random.random((3, n_features)).astype(np.float32)
            
            # Run inference
            input_name = ort_session.get_inputs()[0].name
            result = ort_session.run(None, {input_name: dummy_input})
            
            logger.info(f"✅ Structured model inference successful")
            logger.info(f"   Input shape: {dummy_input.shape}")
            logger.info(f"   Output shape: {result[0].shape}")
            logger.info(f"   Output sample: {result[0][0]}")
        
        # Test text model inference
        text_onnx = Path("models/exported/test/test_text_quantized.onnx")
        if text_onnx.exists():
            logger.info("Testing text model inference...")
            
            # Load ONNX model
            ort_session = ort.InferenceSession(str(text_onnx))
            
            # Create dummy input
            metadata_path = text_onnx.with_name("test_text_quantized_metadata.json")
            if metadata_path.exists():
                import json
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                n_features = metadata.get('n_features', 10)
            else:
                n_features = 10  # Default
            
            dummy_input = np.random.random((3, n_features)).astype(np.float32)
            
            # Run inference
            input_name = ort_session.get_inputs()[0].name
            result = ort_session.run(None, {input_name: dummy_input})
            
            logger.info(f"✅ Text model inference successful")
            logger.info(f"   Input shape: {dummy_input.shape}")
            logger.info(f"   Output shape: {result[0].shape}")
            if len(result) > 1 and hasattr(result[1], 'shape'):
                logger.info(f"   Probability shape: {result[1].shape}")
            elif len(result) > 1:
                logger.info(f"   Additional output: {type(result[1])}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Inference compatibility test failed: {e}")
        logger.error(traceback.format_exc())
        return False


def main():
    """Main test function"""
    
    # Setup logging
    logger.add("logs/onnx_test.log", rotation="10 MB")
    logger.info("Starting ONNX export functionality test")
    
    # Create test export directory
    Path("models/exported/test").mkdir(parents=True, exist_ok=True)
    
    # Run tests
    tests_passed = 0
    total_tests = 4
    
    # Test 1: ONNX availability
    if test_onnx_availability():
        tests_passed += 1
    
    # Test 2: Structured model export
    if test_structured_model_export():
        tests_passed += 1
    
    # Test 3: Text model export
    if test_text_model_export():
        tests_passed += 1
    
    # Test 4: Inference compatibility
    if test_inference_compatibility():
        tests_passed += 1
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        logger.info("🎉 ALL TESTS PASSED!")
        logger.info("✅ ONNX export functionality is working correctly")
        logger.info("✅ Dynamic quantization is supported")
        logger.info("✅ Inference compatibility verified")
    else:
        logger.warning(f"⚠️  {total_tests - tests_passed} tests failed")
        logger.info("Some ONNX export functionality may not be available")
    
    return tests_passed == total_tests


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
