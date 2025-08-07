#!/usr/bin/env python3
"""
Quick Start Script for Risk Engine

This script provides a quick demonstration of the main features
of the Risk Engine without requiring any setup.
"""

import sys
import os
from pathlib import Path

# Add the src directory to the Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from datetime import datetime, timedelta
import pandas as pd
import numpy as np

def main():
    print("🚀 Risk Engine - Quick Start Demo")
    print("=" * 50)
    
    try:
        # Import modules
        from data.data_pipeline import DataPipeline
        from models.risk_models import RiskModels
        from backtesting.backtester import Backtester
        
        print("✅ All modules imported successfully!")
        
        # Initialize components
        print("\n📊 Initializing components...")
        pipeline = DataPipeline()
        risk_models = RiskModels()
        backtester = Backtester()
        
        # Fetch sample data
        print("\n📈 Fetching sample data...")
        symbols = ['AAPL', 'GOOGL', 'MSFT']
        start_date = (datetime.now() - timedelta(days=180)).strftime('%Y-%m-%d')
        end_date = datetime.now().strftime('%Y-%m-%d')
        
        data = pipeline.fetch_data(symbols, start_date, end_date)
        data = pipeline.clean_data(data)
        data = pipeline.calculate_returns(data)
        
        print(f"✅ Fetched {len(data)} rows of data for {symbols}")
        
        # Calculate risk metrics
        print("\n⚠️ Calculating risk metrics...")
        
        # VaR
        var_result = risk_models.calculate_var(data, confidence_level=0.95, method='historical')
        print(f"   95% VaR: {var_result.get('current_var', 'N/A')}")
        
        # Volatility
        vol_result = risk_models.calculate_volatility(data, method='rolling')
        print(f"   Rolling Volatility: {vol_result.get('current_volatility', 'N/A')}")
        
        # Correlation
        corr_matrix = risk_models.calculate_correlation_matrix(data)
        print(f"   Correlation Matrix Shape: {corr_matrix.shape}")
        
        # PCA
        pca_result = risk_models.perform_pca(data)
        print(f"   PCA Components: {len(pca_result['explained_variance_ratio'])}")
        print(f"   Explained Variance (PC1): {pca_result['explained_variance_ratio'][0]:.1%}")
        
        # Run backtest
        print("\n🔄 Running backtest...")
        result = backtester.run_backtest(data, 'buy_and_hold')
        metrics = result['performance_metrics']
        
        print(f"   Strategy: {result['strategy']}")
        print(f"   Total Return: {metrics.get('total_return', 0):.2%}")
        print(f"   Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        print(f"   Max Drawdown: {metrics.get('max_drawdown', 0):.2%}")
        
        # Strategy comparison
        print("\n📊 Comparing strategies...")
        strategies = ['buy_and_hold', 'moving_average', 'momentum']
        comparison = backtester.compare_strategies(data, strategies)
        
        print("   Strategy Performance:")
        for _, row in comparison.iterrows():
            print(f"   {row['strategy']}: {row.get('total_return', 0):.2%} return, {row.get('sharpe_ratio', 0):.2f} Sharpe")
        
        print("\n🎉 Quick Start Demo Completed Successfully!")
        print("=" * 50)
        
        print("\n📋 What you just saw:")
        print("  ✅ Data fetching from Yahoo Finance")
        print("  ✅ Data cleaning and preprocessing")
        print("  ✅ Return calculations")
        print("  ✅ Value at Risk (VaR) calculations")
        print("  ✅ Volatility modeling")
        print("  ✅ Correlation analysis")
        print("  ✅ Principal Component Analysis (PCA)")
        print("  ✅ Backtesting framework")
        print("  ✅ Strategy comparison")
        
        print("\n🚀 Next Steps:")
        print("  1. Run full demo: python -m src.main demo")
        print("  2. Start web API: python -m src.main serve")
        print("  3. Explore specific features:")
        print("     - python -m src.main calculate-var --help")
        print("     - python -m src.main run-backtest --help")
        print("     - python -m src.main perform-pca --help")
        
        print("\n📚 Learn More:")
        print("  - Check out the notebooks/ directory for detailed examples")
        print("  - Read the README.md for comprehensive documentation")
        print("  - Visit the API docs at http://localhost:8000/docs when running the server")
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\n💡 To fix this, install the required dependencies:")
        print("   pip install -r requirements.txt")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 This might be due to:")
        print("   - Missing dependencies")
        print("   - Network connectivity issues")
        print("   - Data source availability")
        print("\n   Try running: pip install -r requirements.txt")

if __name__ == "__main__":
    main() 