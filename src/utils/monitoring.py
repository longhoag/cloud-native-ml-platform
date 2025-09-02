"""
Monitoring and logging utilities for ML serving
"""

import time
from typing import Dict, Any, Optional, List
from collections import defaultdict, deque
from dataclasses import dataclass
from loguru import logger
import json
import os
from pathlib import Path


@dataclass
class PredictionMetrics:
    """Data class for prediction metrics"""
    timestamp: float
    ticker: str
    prediction: str
    confidence: float
    prediction_time: float
    models_used: List[str]


class ModelMonitor:
    """Monitor model performance, latency, and data patterns"""
    
    def __init__(self, max_history: int = 1000):
        self.max_history = max_history
        self.prediction_history = deque(maxlen=max_history)
        self.latency_history = deque(maxlen=max_history)
        self.error_counts = defaultdict(int)
        self.start_time = time.time()
        
        # Metrics aggregation
        self.total_predictions = 0
        self.successful_predictions = 0
        self.failed_predictions = 0
        
        # Performance thresholds
        self.latency_threshold_ms = 1000  # 1 second warning threshold
        self.confidence_threshold = 0.3   # Low confidence warning
        
        logger.info("ModelMonitor initialized")
    
    def log_prediction(
        self,
        prediction: str,
        confidence: float,
        timestamp: float,
        ticker: str = "",
        prediction_time: float = 0.0,
        models_used: Optional[List[str]] = None
    ) -> None:
        """Log prediction results and update metrics"""
        
        self.total_predictions += 1
        
        if prediction != "error":
            self.successful_predictions += 1
        else:
            self.failed_predictions += 1
            self.error_counts[ticker] += 1
        
        # Store metrics
        metrics = PredictionMetrics(
            timestamp=timestamp,
            ticker=ticker,
            prediction=prediction,
            confidence=confidence,
            prediction_time=prediction_time,
            models_used=models_used or []
        )
        
        self.prediction_history.append(metrics)
        self.latency_history.append(prediction_time)
        
        # Log warnings for performance issues
        latency_ms = prediction_time * 1000
        if latency_ms > self.latency_threshold_ms:
            logger.warning(
                f"High latency detected: {latency_ms:.2f}ms for {ticker} "
                f"(threshold: {self.latency_threshold_ms}ms)"
            )
        
        if confidence < self.confidence_threshold and prediction != "error":
            logger.warning(
                f"Low confidence prediction: {confidence:.3f} for {ticker} "
                f"(threshold: {self.confidence_threshold})"
            )
        
        # Standard logging
        logger.info(
            f"Prediction logged - Ticker: {ticker}, "
            f"Prediction: {prediction}, Confidence: {confidence:.3f}, "
            f"Latency: {latency_ms:.2f}ms"
        )
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get comprehensive metrics summary"""
        
        current_time = time.time()
        uptime_hours = (current_time - self.start_time) / 3600
        
        # Calculate latency statistics
        latency_stats = {}
        if self.latency_history:
            latencies_ms = [lat * 1000 for lat in self.latency_history]
            latency_stats = {
                "mean_ms": sum(latencies_ms) / len(latencies_ms),
                "min_ms": min(latencies_ms),
                "max_ms": max(latencies_ms),
                "p95_ms": (
                    sorted(latencies_ms)[int(0.95 * len(latencies_ms))]
                    if latencies_ms else 0
                ),
                "p99_ms": (
                    sorted(latencies_ms)[int(0.99 * len(latencies_ms))]
                    if latencies_ms else 0
                )
            }
        
        # Calculate prediction distribution
        prediction_dist = defaultdict(int)
        confidence_values = []
        ticker_counts = defaultdict(int)
        
        for metrics in self.prediction_history:
            prediction_dist[metrics.prediction] += 1
            if metrics.prediction != "error":
                confidence_values.append(metrics.confidence)
            ticker_counts[metrics.ticker] += 1
        
        # Calculate confidence statistics
        confidence_stats = {}
        if confidence_values:
            confidence_stats = {
                "mean": sum(confidence_values) / len(confidence_values),
                "min": min(confidence_values),
                "max": max(confidence_values),
                "below_threshold": sum(
                    1 for c in confidence_values if c < self.confidence_threshold
                )
            }
        
        return {
            "uptime_hours": round(uptime_hours, 2),
            "total_predictions": self.total_predictions,
            "successful_predictions": self.successful_predictions,
            "failed_predictions": self.failed_predictions,
            "success_rate": (
                self.successful_predictions / self.total_predictions
                if self.total_predictions > 0 else 0
            ),
            "predictions_per_hour": (
                self.total_predictions / uptime_hours if uptime_hours > 0 else 0
            ),
            "latency_stats": latency_stats,
            "prediction_distribution": dict(prediction_dist),
            "confidence_stats": confidence_stats,
            "top_tickers": dict(
                sorted(ticker_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            ),
            "error_counts": dict(self.error_counts),
            "thresholds": {
                "latency_ms": self.latency_threshold_ms,
                "confidence": self.confidence_threshold
            },
            "timestamp": current_time
        }
    
    def check_health(self) -> Dict[str, Any]:
        """Check overall system health"""
        
        metrics = self.get_metrics_summary()
        
        # Health indicators
        health_issues = []
        
        # Check success rate
        if metrics["success_rate"] < 0.95 and self.total_predictions > 10:
            health_issues.append(f"Low success rate: {metrics['success_rate']:.2%}")
        
        # Check recent latency
        if self.latency_history and len(self.latency_history) >= 10:
            recent_latencies = list(self.latency_history)[-10:]
            avg_recent_latency_ms = sum(recent_latencies) * 100  # Convert to ms
            if avg_recent_latency_ms > self.latency_threshold_ms:
                health_issues.append(f"High recent latency: {avg_recent_latency_ms:.2f}ms")
        
        # Check error rate
        if self.failed_predictions > self.successful_predictions and self.total_predictions > 5:
            health_issues.append("More failures than successes")
        
        health_status = "healthy" if not health_issues else "degraded"
        
        return {
            "status": health_status,
            "issues": health_issues,
            "metrics_summary": {
                "total_predictions": metrics["total_predictions"],
                "success_rate": f"{metrics['success_rate']:.2%}",
                "avg_latency_ms": (
                    f"{metrics['latency_stats']['mean_ms']:.2f}"
                    if metrics['latency_stats'] else "N/A"
                ),
                "uptime_hours": metrics["uptime_hours"]
            },
            "timestamp": time.time()
        }
    
    def check_data_drift(self, current_data: Dict, reference_data: Dict) -> Dict[str, Any]:
        """Check for data drift between current and reference data"""
        
        drift_detected = False
        drift_details = {}
        
        # Simple drift detection based on feature statistics
        for feature, current_value in current_data.items():
            if feature in reference_data:
                reference_value = reference_data[feature]
                
                # Check for significant deviation (>50% change)
                is_numeric = (
                    isinstance(current_value, (int, float)) and
                    isinstance(reference_value, (int, float))
                )
                if is_numeric:
                    if reference_value != 0:
                        deviation = abs(current_value - reference_value) / abs(reference_value)
                        if deviation > 0.5:  # 50% threshold
                            drift_detected = True
                            drift_details[feature] = {
                                "current": current_value,
                                "reference": reference_value,
                                "deviation": deviation
                            }
        
        if drift_detected:
            logger.warning(f"Data drift detected in features: {list(drift_details.keys())}")
        
        return {
            "drift_detected": drift_detected,
            "features_with_drift": list(drift_details.keys()),
            "drift_details": drift_details,
            "timestamp": time.time()
        }
    
    def export_metrics(self, filepath: str) -> bool:
        """Export metrics to file"""
        try:
            metrics = self.get_metrics_summary()
            
            # Convert deque to list for JSON serialization
            metrics["recent_predictions"] = [
                {
                    "timestamp": m.timestamp,
                    "ticker": m.ticker,
                    "prediction": m.prediction,
                    "confidence": m.confidence,
                    "prediction_time": m.prediction_time,
                    "models_used": m.models_used
                }
                for m in list(self.prediction_history)[-100:]  # Last 100 predictions
            ]
            
            # Ensure directory exists
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=2)
            
            logger.info(f"Metrics exported to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export metrics: {e}")
            return False
    
    def reset_metrics(self) -> None:
        """Reset all metrics (useful for testing)"""
        self.prediction_history.clear()
        self.latency_history.clear()
        self.error_counts.clear()
        self.total_predictions = 0
        self.successful_predictions = 0
        self.failed_predictions = 0
        self.start_time = time.time()
        
        logger.info("Metrics reset")


class PerformanceProfiler:
    """Simple profiler for API endpoints"""
    
    def __init__(self):
        self.endpoint_metrics = defaultdict(list)
    
    def record_request(self, endpoint: str, duration: float, status_code: int):
        """Record API request metrics"""
        self.endpoint_metrics[endpoint].append({
            "duration": duration,
            "status_code": status_code,
            "timestamp": time.time()
        })
        
        # Keep only last 1000 requests per endpoint
        if len(self.endpoint_metrics[endpoint]) > 1000:
            self.endpoint_metrics[endpoint] = self.endpoint_metrics[endpoint][-1000:]
    
    def get_endpoint_stats(self, endpoint: str) -> Dict[str, Any]:
        """Get statistics for specific endpoint"""
        if endpoint not in self.endpoint_metrics:
            return {"error": "No data for endpoint"}
        
        metrics = self.endpoint_metrics[endpoint]
        durations = [m["duration"] for m in metrics]
        status_codes = [m["status_code"] for m in metrics]
        
        return {
            "total_requests": len(metrics),
            "avg_duration_ms": sum(durations) / len(durations) * 1000,
            "min_duration_ms": min(durations) * 1000,
            "max_duration_ms": max(durations) * 1000,
            "success_rate": (
                sum(1 for code in status_codes if 200 <= code < 300) / len(status_codes)
            ),
            "status_distribution": {
                str(code): status_codes.count(code) for code in set(status_codes)
            }
        }
