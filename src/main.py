"""
Main Application Entry Point for Risk Engine

This module provides the main entry point for the risk engine application,
including command-line interface and example usage.
"""

import click
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import uvicorn
from pathlib import Path

from .data.data_pipeline import DataPipeline
from .models.risk_models import RiskModels
from .backtesting.backtester import Backtester, BuyAndHoldStrategy, MovingAverageStrategy, MeanReversionStrategy, MomentumStrategy
from .api.main import app

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@click.group()
def cli():
    """Risk Engine - A comprehensive risk management system."""
    pass


@cli.command()
@click.option('--host', default='0.0.0.0', help='Host to bind to')
@click.option('--port', default=8000, help='Port to bind to')
@click.option('--reload', is_flag=True, help='Enable auto-reload')
def serve(host, port, reload):
    """Start the FastAPI web server."""
    logger.info(f"Starting Risk Engine API server on {host}:{port}")
    uvicorn.run(app, host=host, port=port, reload=reload)


@cli.command()
@click.option('--symbols', '-s', multiple=True, default=['AAPL', 'GOOGL', 'MSFT'], help='Stock symbols')
@click.option('--start-date', default=None, help='Start date (YYYY-MM-DD)')
@click.option('--end-date', default=None, help='End date (YYYY-MM-DD)')
@click.option('--source', default='yahoo', help='Data source')
def fetch_data(symbols, start_date, end_date, source):
    """Fetch and display financial data."""
    try:
        pipeline = DataPipeline()
        data = pipeline.fetch_data(list(symbols), start_date, end_date, source)
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        print(f"\nFetched data for {symbols}:")
        print(f"Rows: {len(data)}")
        print(f"Date range: {data['Date'].min()} to {data['Date'].max()}")
        print(f"Symbols: {data['Symbol'].unique()}")
        print("\nSample data:")
        print(data.head(10))
        
    except Exception as e:
        logger.error(f"Error fetching data: {e}")
        raise click.ClickException(str(e))


@cli.command()
@click.option('--symbols', '-s', multiple=True, default=['AAPL', 'GOOGL', 'MSFT'], help='Stock symbols')
@click.option('--confidence', default=0.95, help='VaR confidence level')
@click.option('--method', default='historical', help='VaR method')
def calculate_var(symbols, confidence, method):
    """Calculate Value at Risk."""
    try:
        pipeline = DataPipeline()
        risk_models = RiskModels()
        
        # Fetch data
        data = pipeline.fetch_data(list(symbols))
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        # Calculate VaR
        var_result = risk_models.calculate_var(
            data=data,
            confidence_level=confidence,
            method=method
        )
        
        print(f"\nVaR Results ({method.upper()} method, {confidence*100}% confidence):")
        print(f"Current VaR: {var_result.get('current_var', 'N/A')}")
        print(f"Method: {var_result['method']}")
        print(f"Window: {var_result.get('window', 'N/A')}")
        
    except Exception as e:
        logger.error(f"Error calculating VaR: {e}")
        raise click.ClickException(str(e))


@cli.command()
@click.option('--symbols', '-s', multiple=True, default=['AAPL', 'GOOGL', 'MSFT'], help='Stock symbols')
@click.option('--method', default='rolling', help='Volatility method')
@click.option('--window', default=252, help='Rolling window')
def calculate_volatility(symbols, method, window):
    """Calculate volatility."""
    try:
        pipeline = DataPipeline()
        risk_models = RiskModels()
        
        # Fetch data
        data = pipeline.fetch_data(list(symbols))
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        # Calculate volatility
        vol_result = risk_models.calculate_volatility(
            data=data,
            method=method,
            window=window
        )
        
        print(f"\nVolatility Results ({method.upper()} method, {window}-day window):")
        if method == 'garch':
            for symbol, result in vol_result['results'].items():
                if result:
                    print(f"{symbol}: {result['current_volatility']:.2%}")
        else:
            print(f"Current Volatility: {vol_result.get('current_volatility', 'N/A')}")
        
    except Exception as e:
        logger.error(f"Error calculating volatility: {e}")
        raise click.ClickException(str(e))


@cli.command()
@click.option('--symbols', '-s', multiple=True, default=['AAPL', 'GOOGL', 'MSFT'], help='Stock symbols')
@click.option('--strategy', default='buy_and_hold', help='Trading strategy')
@click.option('--capital', default=100000, help='Initial capital')
@click.option('--start-date', default=None, help='Backtest start date')
@click.option('--end-date', default=None, help='Backtest end date')
def run_backtest(symbols, strategy, capital, start_date, end_date):
    """Run backtest for a trading strategy."""
    try:
        pipeline = DataPipeline()
        backtester = Backtester(initial_capital=capital)
        
        # Fetch data
        data = pipeline.fetch_data(list(symbols), start_date, end_date)
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        # Run backtest
        result = backtester.run_backtest(data, strategy, start_date, end_date)
        
        # Generate report
        report = backtester.generate_report(result)
        print(report)
        
    except Exception as e:
        logger.error(f"Error running backtest: {e}")
        raise click.ClickException(str(e))


@cli.command()
@click.option('--symbols', '-s', multiple=True, default=['AAPL', 'GOOGL', 'MSFT', 'AMZN'], help='Stock symbols')
@click.option('--strategies', multiple=True, default=['buy_and_hold', 'moving_average', 'momentum'], help='Strategies to compare')
def compare_strategies(symbols, strategies):
    """Compare multiple trading strategies."""
    try:
        pipeline = DataPipeline()
        backtester = Backtester()
        
        # Fetch data
        data = pipeline.fetch_data(list(symbols))
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        # Compare strategies
        comparison = backtester.compare_strategies(data, list(strategies))
        
        print(f"\nStrategy Comparison Results:")
        print("=" * 80)
        print(comparison.to_string(index=False))
        
    except Exception as e:
        logger.error(f"Error comparing strategies: {e}")
        raise click.ClickException(str(e))


@cli.command()
@click.option('--symbols', '-s', multiple=True, default=['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA'], help='Stock symbols')
@click.option('--components', default=None, type=int, help='Number of PCA components')
def perform_pca(symbols, components):
    """Perform Principal Component Analysis."""
    try:
        pipeline = DataPipeline()
        risk_models = RiskModels()
        
        # Fetch data
        data = pipeline.fetch_data(list(symbols))
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        # Perform PCA
        pca_result = risk_models.perform_pca(data, n_components=components)
        
        print(f"\nPCA Results:")
        print(f"Number of components: {len(pca_result['explained_variance_ratio'])}")
        print(f"Explained variance ratios:")
        for i, ratio in enumerate(pca_result['explained_variance_ratio']):
            print(f"  PC{i+1}: {ratio:.2%}")
        print(f"Cumulative explained variance: {pca_result['cumulative_variance_ratio'][-1]:.2%}")
        
    except Exception as e:
        logger.error(f"Error performing PCA: {e}")
        raise click.ClickException(str(e))


@cli.command()
@click.option('--symbols', '-s', multiple=True, default=['AAPL', 'GOOGL', 'MSFT'], help='Stock symbols')
def calculate_correlation(symbols):
    """Calculate correlation matrix."""
    try:
        pipeline = DataPipeline()
        risk_models = RiskModels()
        
        # Fetch data
        data = pipeline.fetch_data(list(symbols))
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        # Calculate correlation
        corr_matrix = risk_models.calculate_correlation_matrix(data)
        
        print(f"\nCorrelation Matrix:")
        print(corr_matrix.round(3))
        
    except Exception as e:
        logger.error(f"Error calculating correlation: {e}")
        raise click.ClickException(str(e))


@cli.command()
def demo():
    """Run a comprehensive demonstration of the risk engine."""
    try:
        print("🚀 Risk Engine Demo")
        print("=" * 50)
        
        # Initialize components
        pipeline = DataPipeline()
        risk_models = RiskModels()
        backtester = Backtester()
        
        # Demo 1: Data Fetching
        print("\n1. 📊 Data Pipeline Demo")
        symbols = ['AAPL', 'GOOGL', 'MSFT']
        data = pipeline.fetch_data(symbols)
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        print(f"   Fetched {len(data)} rows of data for {symbols}")
        
        # Demo 2: Risk Calculations
        print("\n2. ⚠️ Risk Calculations Demo")
        var_result = risk_models.calculate_var(data, confidence_level=0.95, method='historical')
        vol_result = risk_models.calculate_volatility(data, method='rolling')
        print(f"   95% VaR: {var_result.get('current_var', 'N/A')}")
        print(f"   Rolling Volatility: {vol_result.get('current_volatility', 'N/A')}")
        
        # Demo 3: PCA Analysis
        print("\n3. 📈 PCA Analysis Demo")
        pca_result = risk_models.perform_pca(data)
        print(f"   Explained variance by first 2 components: {sum(pca_result['explained_variance_ratio'][:2]):.1%}")
        
        # Demo 4: Backtesting
        print("\n4. 🔄 Backtesting Demo")
        result = backtester.run_backtest(data, 'buy_and_hold')
        metrics = result['performance_metrics']
        print(f"   Strategy: {result['strategy']}")
        print(f"   Total Return: {metrics.get('total_return', 0):.2%}")
        print(f"   Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        
        # Demo 5: Strategy Comparison
        print("\n5. 📊 Strategy Comparison Demo")
        strategies = ['buy_and_hold', 'moving_average', 'momentum']
        comparison = backtester.compare_strategies(data, strategies)
        print("   Strategy Performance:")
        for _, row in comparison.iterrows():
            print(f"   {row['strategy']}: {row.get('total_return', 0):.2%} return, {row.get('sharpe_ratio', 0):.2f} Sharpe")
        
        print("\n✅ Demo completed successfully!")
        print("\nTo explore more features:")
        print("  - Start the web API: python -m src.main serve")
        print("  - Run specific analyses: python -m src.main --help")
        
    except Exception as e:
        logger.error(f"Error in demo: {e}")
        raise click.ClickException(str(e))


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main() 