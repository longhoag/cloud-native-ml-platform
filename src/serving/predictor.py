"""
Prediction logic and model inference
"""

import os
import pickle
import time
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger

# Import our model classes
from src.models.structured_model import XGBoostModel, RandomForestModel
from src.models.text_model import LogisticRegressionTextModel
try:
    from src.models.image_model import ResNet18ImageModel
    IMAGE_MODEL_AVAILABLE = True
except ImportError:
    logger.warning("Image model not available (PyTorch not installed)")
    IMAGE_MODEL_AVAILABLE = False
    ResNet18ImageModel = None

try:
    from src.models.ensemble_model import EnsembleModel
    ENSEMBLE_MODEL_AVAILABLE = True
except ImportError:
    logger.warning("Ensemble model not available")
    ENSEMBLE_MODEL_AVAILABLE = False
    EnsembleModel = None

from src.utils.monitoring import ModelMonitor


class StockPredictor:
    """Main predictor class that coordinates all models"""
    
    def __init__(self, models_dir: str = "models/trained"):
        self.models_dir = Path(models_dir)
        self.structured_model: Optional[XGBoostModel] = None
        self.text_model: Optional[LogisticRegressionTextModel] = None
        self.image_model: Optional[ResNet18ImageModel] = None
        self.ensemble_model: Optional[EnsembleModel] = None
        
        # Monitoring
        self.monitor = ModelMonitor()
        self.prediction_count = 0
        
        # Model performance cache
        self._last_prediction_time = None
        self._model_health_status = {}
        
        logger.info("StockPredictor initialized")
    
    def load_models(self) -> bool:
        """Load all trained models"""
        try:
            logger.info("Loading models...")
            start_time = time.time()
            
            # Load structured model (XGBoost by default)
            structured_path = self.models_dir / "xgboost_model.pkl"
            if structured_path.exists():
                try:
                    self.structured_model = XGBoostModel()
                    with open(structured_path, 'rb') as f:
                        model_data = pickle.load(f)
                        self.structured_model.model = model_data['model']
                        self.structured_model.feature_names = model_data.get('feature_names', [])
                    self._model_health_status['structured'] = True
                    logger.info("Structured model loaded successfully")
                except Exception as e:
                    logger.warning(f"Failed to load structured model: {e}")
                    self._model_health_status['structured'] = False
            
            # Load text model
            text_path = self.models_dir / "text_model.pkl"
            if text_path.exists():
                try:
                    self.text_model = LogisticRegressionTextModel()
                    with open(text_path, 'rb') as f:
                        model_data = pickle.load(f)
                        self.text_model.model = model_data['model']
                        self.text_model.vectorizer = model_data.get('vectorizer')
                    self._model_health_status['text'] = True
                    logger.info("Text model loaded successfully")
                except Exception as e:
                    logger.warning(f"Failed to load text model: {e}")
                    self._model_health_status['text'] = False
            
            # Load image model
            image_path = self.models_dir / "image_model.pkl"
            if image_path.exists() and IMAGE_MODEL_AVAILABLE:
                try:
                    self.image_model = ResNet18ImageModel()
                    with open(image_path, 'rb') as f:
                        model_data = pickle.load(f)
                        self.image_model.model = model_data['model']
                    self._model_health_status['image'] = True
                    logger.info("Image model loaded successfully")
                except Exception as e:
                    logger.warning(f"Failed to load image model: {e}")
                    self._model_health_status['image'] = False
            elif not IMAGE_MODEL_AVAILABLE:
                logger.info("Image model skipped (PyTorch not available)")
                self._model_health_status['image'] = False
            
            # Load ensemble model
            ensemble_path = self.models_dir / "ensemble_model.pkl"
            if ensemble_path.exists() and ENSEMBLE_MODEL_AVAILABLE:
                try:
                    with open(ensemble_path, 'rb') as f:
                        self.ensemble_model = pickle.load(f)
                    self._model_health_status['ensemble'] = True
                    logger.info("Ensemble model loaded successfully")
                except Exception as e:
                    logger.warning(f"Failed to load ensemble model: {e}")
                    self._model_health_status['ensemble'] = False
            elif not ENSEMBLE_MODEL_AVAILABLE:
                logger.info("Ensemble model skipped (not available)")
                self._model_health_status['ensemble'] = False
            
            load_time = time.time() - start_time
            logger.info(f"Models loaded in {load_time:.2f} seconds")
            
            # Check if at least one model is available
            if any(self._model_health_status.values()):
                return True
            else:
                logger.error("No models could be loaded successfully")
                return False
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False
    
    def predict(self, ticker: str, horizon_days: int = 1) -> Dict[str, Any]:
        """Make prediction for given stock ticker"""
        start_time = time.time()
        self.prediction_count += 1
        
        try:
            logger.info(f"Making prediction for {ticker} with horizon {horizon_days} days")
            
            # Initialize prediction components
            predictions = {}
            confidence_scores = {}
            individual_scores = {}
            
            # Generate mock features for demonstration
            # In production, these would come from real data ingestion
            structured_features = self._generate_mock_structured_features(ticker)
            text_features = self._generate_mock_text_features(ticker)
            image_features = self._generate_mock_image_features(ticker)
            
            # Structured model prediction
            if self.structured_model and self._model_health_status.get('structured', False):
                try:
                    structured_pred = self.structured_model.predict(structured_features)
                    structured_proba = self.structured_model.predict_proba(structured_features)
                    predictions['structured'] = (
                        structured_pred[0] if len(structured_pred) > 0 else 0
                    )
                    confidence_scores['structured'] = (
                        float(np.max(structured_proba[0]))
                        if len(structured_proba) > 0 else 0.5
                    )
                    individual_scores['structured'] = {
                        'prediction': predictions['structured'],
                        'confidence': confidence_scores['structured'],
                        'probabilities': (
                            structured_proba[0].tolist()
                            if len(structured_proba) > 0 else [0.5, 0.5]
                        )
                    }
                    logger.debug(f"Structured prediction: {predictions['structured']}")
                except Exception as e:
                    logger.warning(f"Structured model prediction failed: {e}")
                    individual_scores['structured'] = {'error': str(e)}
            
            # Text model prediction
            if self.text_model and self._model_health_status.get('text', False):
                try:
                    text_pred = self.text_model.predict(text_features)
                    text_proba = self.text_model.predict_proba(text_features)
                    predictions['text'] = text_pred[0] if len(text_pred) > 0 else 0
                    confidence_scores['text'] = (
                        float(np.max(text_proba[0])) if len(text_proba) > 0 else 0.5
                    )
                    individual_scores['text'] = {
                        'prediction': predictions['text'],
                        'confidence': confidence_scores['text'],
                        'probabilities': (
                            text_proba[0].tolist() if len(text_proba) > 0 else [0.5, 0.5]
                        )
                    }
                    logger.debug(f"Text prediction: {predictions['text']}")
                except Exception as e:
                    logger.warning(f"Text model prediction failed: {e}")
                    individual_scores['text'] = {'error': str(e)}

            # Image model prediction
            if self.image_model and self._model_health_status.get('image', False):
                try:
                    image_pred = self.image_model.predict(image_features)
                    image_proba = self.image_model.predict_proba(image_features)
                    predictions['image'] = image_pred[0] if len(image_pred) > 0 else 0
                    confidence_scores['image'] = (
                        float(np.max(image_proba[0])) if len(image_proba) > 0 else 0.5
                    )
                    individual_scores['image'] = {
                        'prediction': predictions['image'],
                        'confidence': confidence_scores['image'],
                        'probabilities': (
                            image_proba[0].tolist() if len(image_proba) > 0 else [0.5, 0.5]
                        )
                    }
                    logger.debug(f"Image prediction: {predictions['image']}")
                except Exception as e:
                    logger.warning(f"Image model prediction failed: {e}")
                    individual_scores['image'] = {'error': str(e)}

            # Ensemble prediction
            final_prediction = "neutral"
            final_confidence = 0.5

            ensemble_available = (
                self.ensemble_model and
                self._model_health_status.get('ensemble', False) and
                predictions
            )
            if ensemble_available:
                try:
                    # Prepare ensemble features
                    ensemble_features = []
                    for modality in ['structured', 'text', 'image']:
                        if modality in predictions:
                            ensemble_features.extend([
                                predictions[modality],
                                confidence_scores[modality]
                            ])
                        else:
                            ensemble_features.extend([0, 0.5])  # Default values

                    if len(ensemble_features) >= 6:  # Expected feature count
                        ensemble_input = np.array([ensemble_features])
                        ensemble_pred = self.ensemble_model.predict(ensemble_input)
                        ensemble_proba = self.ensemble_model.predict_proba(ensemble_input)

                        final_prediction = "up" if ensemble_pred[0] == 1 else "down"
                        final_confidence = float(np.max(ensemble_proba[0]))

                        logger.debug(
                            f"Ensemble prediction: {final_prediction} ({final_confidence:.3f})"
                        )
                except Exception as e:
                    logger.warning(f"Ensemble prediction failed: {e}")
            
            # Fallback to majority voting if ensemble fails
            if final_prediction == "neutral" and predictions:
                votes = [1 if pred == 1 else 0 for pred in predictions.values()]
                if votes:
                    final_prediction = "up" if sum(votes) > len(votes) / 2 else "down"
                    final_confidence = sum(confidence_scores.values()) / len(confidence_scores)
            
            # Calculate prediction time
            prediction_time = time.time() - start_time
            self._last_prediction_time = prediction_time
            
            # Prepare response
            response = {
                "ticker": ticker,
                "horizon_days": horizon_days,
                "prediction": final_prediction,
                "confidence": round(final_confidence, 4),
                "individual_scores": individual_scores,
                "metadata": {
                    "prediction_time_ms": round(prediction_time * 1000, 2),
                    "models_used": list(predictions.keys()),
                    "timestamp": time.time(),
                    "prediction_id": self.prediction_count
                }
            }
            
            # Log prediction for monitoring
            self.monitor.log_prediction(
                prediction=final_prediction,
                confidence=final_confidence,
                timestamp=time.time(),
                ticker=ticker,
                prediction_time=prediction_time
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Prediction failed for {ticker}: {e}")
            return {
                "ticker": ticker,
                "horizon_days": horizon_days,
                "prediction": "error",
                "confidence": 0.0,
                "error": str(e),
                "metadata": {
                    "prediction_time_ms": round((time.time() - start_time) * 1000, 2),
                    "timestamp": time.time(),
                    "prediction_id": self.prediction_count
                }
            }
    
    def _generate_mock_structured_features(self, ticker: str) -> np.ndarray:
        """Generate mock structured features for demonstration"""
        # In production, this would fetch real market data
        np.random.seed(hash(ticker) % 2**32)  # Deterministic randomness based on ticker
        
        features = {
            'open': 150.0 + np.random.normal(0, 5),
            'high': 155.0 + np.random.normal(0, 5),
            'low': 145.0 + np.random.normal(0, 5),
            'close': 152.0 + np.random.normal(0, 5),
            'volume': 1000000 + np.random.normal(0, 200000),
            'rsi': 50 + np.random.normal(0, 15),
            'macd': np.random.normal(0, 1),
            'bb_upper': 160.0 + np.random.normal(0, 3),
            'bb_lower': 140.0 + np.random.normal(0, 3),
            'sma_20': 151.0 + np.random.normal(0, 2)
        }
        
        return np.array([list(features.values())])
    
    def _generate_mock_text_features(self, ticker: str) -> np.ndarray:
        """Generate mock text features for demonstration"""
        # In production, this would process real news/sentiment data
        np.random.seed(hash(ticker + "text") % 2**32)
        
        # Mock sentiment features
        features = {
            'text_negative_mean': np.random.beta(2, 5),  # Skewed towards low values
            'text_negative_std': np.random.uniform(0, 0.3),
            'text_negative_count': np.random.poisson(3),
            'text_neutral_mean': np.random.beta(3, 3),  # Centered distribution
            'text_neutral_std': np.random.uniform(0, 0.4),
            'text_positive_mean': np.random.beta(5, 2),  # Skewed towards high values
            'text_positive_std': np.random.uniform(0, 0.3),
            'text_compound_mean': np.random.normal(0, 0.5),
            'text_compound_std': np.random.uniform(0, 0.4),
            'text_compound_min': np.random.uniform(-1, 0),
            'text_compound_max': np.random.uniform(0, 1)
        }
        
        return np.array([list(features.values())])
    
    def _generate_mock_image_features(self, ticker: str) -> np.ndarray:
        """Generate mock image features for demonstration"""
        # In production, this would process real chart images
        np.random.seed(hash(ticker + "image") % 2**32)
        
        # Mock CNN features (would be extracted from chart images)
        num_features = 512  # Typical CNN feature dimension
        features = np.random.normal(0, 1, (1, num_features))
        
        return features
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get current health status of all models"""
        return {
            "models_loaded": self._model_health_status,
            "last_prediction_time_ms": (
                round(self._last_prediction_time * 1000, 2)
                if self._last_prediction_time else None
            ),
            "total_predictions": self.prediction_count,
            "models_dir": str(self.models_dir),
            "healthy": any(self._model_health_status.values())
        }
