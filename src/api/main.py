"""
FastAPI Main Application for Risk Engine

This module provides a RESTful API for the risk engine, including
endpoints for data fetching, risk calculations, and backtesting.
"""

from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

from ..data.data_pipeline import DataPipeline
from ..models.risk_models import RiskModels
from ..backtesting.backtester import Backtester, BuyAndHoldStrategy, MovingAverageStrategy, MeanReversionStrategy, MomentumStrategy

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Risk Engine API",
    description="A comprehensive risk management system for quantitative finance",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
data_pipeline = DataPipeline()
risk_models = RiskModels()
backtester = Backtester()

# Pydantic models for request/response
class DataRequest(BaseModel):
    symbols: List[str] = Field(..., description="List of stock symbols")
    start_date: Optional[str] = Field(None, description="Start date (YYYY-MM-DD)")
    end_date: Optional[str] = Field(None, description="End date (YYYY-MM-DD)")
    source: str = Field("yahoo", description="Data source (yahoo, fred, quandl)")

class VaRRequest(BaseModel):
    symbols: List[str] = Field(..., description="List of stock symbols")
    confidence_level: float = Field(0.95, ge=0.5, le=0.99, description="VaR confidence level")
    method: str = Field("historical", description="VaR method (historical, parametric, monte_carlo)")
    window: int = Field(252, ge=1, description="Rolling window for calculations")
    portfolio_weights: Optional[List[float]] = Field(None, description="Portfolio weights")

class VolatilityRequest(BaseModel):
    symbols: List[str] = Field(..., description="List of stock symbols")
    method: str = Field("rolling", description="Volatility method (rolling, ewma, garch, realized)")
    window: int = Field(252, ge=1, description="Rolling window for calculations")
    decay_factor: float = Field(0.94, ge=0.1, le=1.0, description="EWMA decay factor")

class BacktestRequest(BaseModel):
    symbols: List[str] = Field(..., description="List of stock symbols")
    strategy: str = Field(..., description="Strategy name (buy_and_hold, moving_average, mean_reversion, momentum)")
    start_date: Optional[str] = Field(None, description="Backtest start date")
    end_date: Optional[str] = Field(None, description="Backtest end date")
    initial_capital: float = Field(100000, ge=1000, description="Initial capital")
    transaction_cost: float = Field(0.001, ge=0, le=0.1, description="Transaction cost")
    rebalance_frequency: str = Field("daily", description="Rebalancing frequency")

class PCARequest(BaseModel):
    symbols: List[str] = Field(..., description="List of stock symbols")
    n_components: Optional[int] = Field(None, ge=1, description="Number of components")
    standardize: bool = Field(True, description="Whether to standardize data")

class FactorModelRequest(BaseModel):
    asset_symbols: List[str] = Field(..., description="Asset symbols")
    factor_symbols: List[str] = Field(..., description="Factor symbols")
    method: str = Field("linear", description="Model fitting method")

# Health check endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Risk Engine API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "data": "/api/v1/data",
            "var": "/api/v1/risk/var",
            "volatility": "/api/v1/risk/volatility",
            "backtest": "/api/v1/backtest",
            "pca": "/api/v1/analysis/pca",
            "correlation": "/api/v1/analysis/correlation",
            "covariance": "/api/v1/analysis/covariance"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# Data endpoints
@app.post("/api/v1/data/fetch")
async def fetch_data(request: DataRequest):
    """Fetch financial data for given symbols."""
    try:
        data = data_pipeline.fetch_data(
            symbols=request.symbols,
            start_date=request.start_date,
            end_date=request.end_date,
            source=request.source
        )
        
        # Clean data and calculate returns
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        return {
            "status": "success",
            "data": {
                "symbols": request.symbols,
                "start_date": request.start_date,
                "end_date": request.end_date,
                "source": request.source,
                "rows": len(data),
                "columns": list(data.columns),
                "sample_data": data.head(10).to_dict(orient='records')
            }
        }
    except Exception as e:
        logger.error(f"Error fetching data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/data/market")
async def get_market_data(
    symbols: Optional[List[str]] = Query(None, description="Market symbols"),
    start_date: Optional[str] = Query(None, description="Start date"),
    end_date: Optional[str] = Query(None, description="End date")
):
    """Get market data for common indices."""
    try:
        data = data_pipeline.get_market_data(symbols, start_date, end_date)
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        return {
            "status": "success",
            "data": {
                "symbols": symbols or ['^GSPC', '^VIX', '^TNX', '^DJI'],
                "rows": len(data),
                "sample_data": data.head(10).to_dict(orient='records')
            }
        }
    except Exception as e:
        logger.error(f"Error fetching market data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Risk calculation endpoints
@app.post("/api/v1/risk/var")
async def calculate_var(request: VaRRequest):
    """Calculate Value at Risk (VaR)."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=request.symbols,
            start_date=(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Calculate VaR
        var_result = risk_models.calculate_var(
            data=data,
            confidence_level=request.confidence_level,
            method=request.method,
            window=request.window,
            portfolio_weights=request.portfolio_weights
        )
        
        return {
            "status": "success",
            "var_result": {
                "method": var_result['method'],
                "confidence_level": var_result['confidence_level'],
                "current_var": var_result.get('current_var'),
                "window": var_result.get('window'),
                "symbols": request.symbols
            }
        }
    except Exception as e:
        logger.error(f"Error calculating VaR: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/risk/volatility")
async def calculate_volatility(request: VolatilityRequest):
    """Calculate volatility using various methods."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=request.symbols,
            start_date=(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Calculate volatility
        vol_result = risk_models.calculate_volatility(
            data=data,
            method=request.method,
            window=request.window,
            decay_factor=request.decay_factor
        )
        
        return {
            "status": "success",
            "volatility_result": {
                "method": vol_result['method'],
                "current_volatility": vol_result.get('current_volatility'),
                "window": vol_result.get('window'),
                "symbols": request.symbols
            }
        }
    except Exception as e:
        logger.error(f"Error calculating volatility: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/risk/beta")
async def calculate_beta(
    asset: str = Query(..., description="Asset symbol"),
    market: str = Query("^GSPC", description="Market symbol")
):
    """Calculate beta relative to market."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=[asset, market],
            start_date=(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Prepare series
        asset_returns = data[data['Symbol'] == asset].set_index('Date')['Returns']
        market_returns = data[data['Symbol'] == market].set_index('Date')['Returns']
        
        # Calculate beta
        beta_result = risk_models.calculate_beta(asset_returns, market_returns)
        
        return {
            "status": "success",
            "beta_result": {
                "asset": asset,
                "market": market,
                "beta": beta_result['beta'],
                "alpha": beta_result['alpha'],
                "r_squared": beta_result['r_squared'],
                "p_value": beta_result['p_value']
            }
        }
    except Exception as e:
        logger.error(f"Error calculating beta: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Backtesting endpoints
@app.post("/api/v1/backtest/run")
async def run_backtest(request: BacktestRequest):
    """Run backtest for a given strategy."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=request.symbols,
            start_date=request.start_date or (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=request.end_date or datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Configure backtester
        backtester.initial_capital = request.initial_capital
        backtester.transaction_cost = request.transaction_cost
        
        # Run backtest
        result = backtester.run_backtest(
            data=data,
            strategy=request.strategy,
            start_date=request.start_date,
            end_date=request.end_date,
            rebalance_frequency=request.rebalance_frequency
        )
        
        # Generate report
        report = backtester.generate_report(result)
        
        return {
            "status": "success",
            "backtest_result": {
                "strategy": result['strategy'],
                "performance_metrics": result['performance_metrics'],
                "final_portfolio_value": result['portfolio_values']['Portfolio_Value'].iloc[-1],
                "total_trades": len(result['trades']) if not result['trades'].empty else 0,
                "report": report
            }
        }
    except Exception as e:
        logger.error(f"Error running backtest: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/backtest/compare")
async def compare_strategies(
    symbols: List[str] = Query(..., description="Stock symbols"),
    strategies: List[str] = Query(..., description="Strategy names"),
    start_date: Optional[str] = Query(None, description="Start date"),
    end_date: Optional[str] = Query(None, description="End date")
):
    """Compare multiple strategies."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=symbols,
            start_date=start_date or (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=end_date or datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Compare strategies
        comparison = backtester.compare_strategies(
            data=data,
            strategies=strategies,
            start_date=start_date,
            end_date=end_date
        )
        
        return {
            "status": "success",
            "comparison": comparison.to_dict(orient='records')
        }
    except Exception as e:
        logger.error(f"Error comparing strategies: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Analysis endpoints
@app.post("/api/v1/analysis/pca")
async def perform_pca(request: PCARequest):
    """Perform Principal Component Analysis."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=request.symbols,
            start_date=(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Perform PCA
        pca_result = risk_models.perform_pca(
            data=data,
            n_components=request.n_components,
            standardize=request.standardize
        )
        
        return {
            "status": "success",
            "pca_result": {
                "n_components": len(pca_result['explained_variance_ratio']),
                "explained_variance_ratio": pca_result['explained_variance_ratio'].tolist(),
                "cumulative_variance_ratio": pca_result['cumulative_variance_ratio'].tolist(),
                "feature_names": pca_result['feature_names']
            }
        }
    except Exception as e:
        logger.error(f"Error performing PCA: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/analysis/correlation")
async def calculate_correlation(
    symbols: List[str] = Query(..., description="Stock symbols"),
    method: str = Query("pearson", description="Correlation method")
):
    """Calculate correlation matrix."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=symbols,
            start_date=(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Calculate correlation
        corr_matrix = risk_models.calculate_correlation_matrix(data, method=method)
        
        return {
            "status": "success",
            "correlation_matrix": corr_matrix.to_dict()
        }
    except Exception as e:
        logger.error(f"Error calculating correlation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/analysis/covariance")
async def calculate_covariance(
    symbols: List[str] = Query(..., description="Stock symbols"),
    method: str = Query("sample", description="Covariance method"),
    window: int = Query(252, description="Rolling window")
):
    """Calculate covariance matrix."""
    try:
        # Fetch data
        data = data_pipeline.fetch_data(
            symbols=symbols,
            start_date=(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        data = data_pipeline.clean_data(data)
        data = data_pipeline.calculate_returns(data)
        
        # Calculate covariance
        cov_matrix = risk_models.calculate_covariance_matrix(data, method=method, window=window)
        
        return {
            "status": "success",
            "covariance_matrix": cov_matrix.to_dict()
        }
    except Exception as e:
        logger.error(f"Error calculating covariance: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 