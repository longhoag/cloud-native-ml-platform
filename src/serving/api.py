"""
FastAPI application for stock prediction service
"""

import time
from typing import Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import uvicorn
from loguru import logger

from src.serving.predictor import StockPredictor
from src.utils.monitoring import ModelMonitor, PerformanceProfiler


class PredictionRequest(BaseModel):
    """Request model for predictions"""
    ticker: str = Field(..., min_length=1, max_length=10, description="Stock ticker symbol")
    horizon_days: int = Field(default=1, ge=1, le=30, description="Prediction horizon in days")
    
    @validator('ticker')
    def ticker_must_be_uppercase(cls, v):
        return v.upper().strip()


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    ticker: str
    horizon_days: int
    prediction: str
    confidence: float
    individual_scores: Dict[str, Any]
    metadata: Dict[str, Any]


class HealthResponse(BaseModel):
    """Response model for health checks"""
    status: str
    timestamp: float
    uptime_seconds: float
    models_loaded: Dict[str, bool]
    version: str = "0.1.0"


# Global variables for application state
predictor: Optional[StockPredictor] = None
monitor: Optional[ModelMonitor] = None
profiler: Optional[PerformanceProfiler] = None
app_start_time: float = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global predictor, monitor, profiler
    
    # Startup
    logger.info("Starting Stock Prediction API...")
    
    # Initialize components
    monitor = ModelMonitor()
    profiler = PerformanceProfiler()
    predictor = StockPredictor()
    
    # Load models
    models_loaded = predictor.load_models()
    if not models_loaded:
        logger.warning("No models could be loaded - API will run in demo mode")
    else:
        logger.info("Models loaded successfully")
    
    logger.info("Stock Prediction API started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Stock Prediction API...")
    
    # Export final metrics
    if monitor:
        monitor.export_metrics("logs/final_metrics.json")
    
    logger.info("Stock Prediction API shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="Stock Prediction API",
    description="Multi-modal ML platform for stock price prediction",
    version="0.1.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_performance_monitoring(request: Request, call_next):
    """Middleware to track API performance"""
    start_time = time.time()
    
    # Process request
    response = await call_next(request)
    
    # Calculate duration
    duration = time.time() - start_time
    
    # Record metrics
    if profiler:
        profiler.record_request(
            endpoint=request.url.path,
            duration=duration,
            status_code=response.status_code
        )
    
    # Add performance headers
    response.headers["X-Response-Time"] = f"{duration * 1000:.2f}ms"
    
    return response


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Stock Prediction API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/healthz"
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_stock(request: PredictionRequest):
    """
    Make stock price prediction
    
    Accepts a ticker symbol and prediction horizon, returns prediction
    with confidence scores from individual models.
    
    Example request:
    ```json
    {
        "ticker": "AAPL",
        "horizon_days": 1
    }
    ```
    
    Returns prediction with per-modality scores and metadata.
    """
    if not predictor:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Predictor service not available"
        )
    
    try:
        logger.info(f"Prediction request received for {request.ticker}")
        
        # Make prediction
        result = predictor.predict(
            ticker=request.ticker,
            horizon_days=request.horizon_days
        )
        
        # Check for prediction errors
        if result.get("prediction") == "error":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Prediction failed: {result.get('error', 'Unknown error')}"
            )
        
        logger.info(
            f"Prediction completed for {request.ticker}: "
            f"{result['prediction']} ({result['confidence']:.3f})"
        )
        
        return PredictionResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/healthz", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    
    Returns system health status including model availability
    and basic performance metrics.
    """
    current_time = time.time()
    uptime = current_time - app_start_time
    
    # Get model health status
    models_loaded = {}
    if predictor:
        health_status = predictor.get_health_status()
        models_loaded = health_status.get("models_loaded", {})
    
    # Determine overall status
    healthy_models = any(models_loaded.values()) if models_loaded else False
    status_text = "healthy" if healthy_models else "degraded"
    
    return HealthResponse(
        status=status_text,
        timestamp=current_time,
        uptime_seconds=uptime,
        models_loaded=models_loaded
    )


@app.get("/health/detailed")
async def detailed_health_check():
    """
    Detailed health check with comprehensive metrics
    """
    if not monitor or not predictor:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Monitoring services not available"
        )
    
    # Get comprehensive health information
    health_info = monitor.check_health()
    predictor_health = predictor.get_health_status()
    metrics_summary = monitor.get_metrics_summary()
    
    return {
        "system_health": health_info,
        "predictor_health": predictor_health,
        "performance_metrics": {
            "total_predictions": metrics_summary["total_predictions"],
            "success_rate": f"{metrics_summary['success_rate']:.2%}",
            "avg_latency_ms": (
                f"{metrics_summary['latency_stats']['mean_ms']:.2f}"
                if metrics_summary['latency_stats'] else "N/A"
            ),
            "uptime_hours": metrics_summary["uptime_hours"]
        },
        "timestamp": time.time()
    }


@app.get("/metrics")
async def get_metrics():
    """
    Get detailed performance metrics
    """
    if not monitor:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Monitoring service not available"
        )
    
    return monitor.get_metrics_summary()


@app.get("/metrics/export")
async def export_metrics():
    """
    Export metrics to file
    """
    if not monitor:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Monitoring service not available"
        )
    
    timestamp = int(time.time())
    filepath = f"logs/metrics_export_{timestamp}.json"
    
    success = monitor.export_metrics(filepath)
    
    if success:
        return {"message": f"Metrics exported to {filepath}"}
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to export metrics"
        )


@app.get("/performance/{endpoint}")
async def get_endpoint_performance(endpoint: str):
    """
    Get performance statistics for specific endpoint
    """
    if not profiler:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Performance profiler not available"
        )
    
    # Clean endpoint path
    endpoint = f"/{endpoint.lstrip('/')}"
    
    stats = profiler.get_endpoint_stats(endpoint)
    
    if "error" in stats:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No data available for endpoint {endpoint}"
        )
    
    return stats


@app.post("/admin/reset-metrics")
async def reset_metrics():
    """
    Reset monitoring metrics (admin endpoint)
    """
    if not monitor:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Monitoring service not available"
        )
    
    monitor.reset_metrics()
    
    return {"message": "Metrics reset successfully"}


# Custom exception handlers
@app.exception_handler(404)
async def not_found_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "message": f"The endpoint {request.url.path} was not found",
            "timestamp": time.time()
        }
    )


@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An internal error occurred",
            "timestamp": time.time()
        }
    )


# Development server runner
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
