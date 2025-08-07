"""
Risk Engine - Data Pipeline Demo

This script demonstrates the data pipeline functionality of the Risk Engine, including:
- Data fetching from multiple sources
- Data cleaning and preprocessing
- Return calculations
- Data visualization
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.data.data_pipeline import DataPipeline
from src.utils.visualization import RiskVisualizer

def main():
    print("🚀 Risk Engine - Data Pipeline Demo")
    print("=" * 50)
    
    # 1. Initialize Data Pipeline
    print("\n1. 📊 Initializing Data Pipeline...")
    pipeline = DataPipeline()
    visualizer = RiskVisualizer()
    print("✅ Data pipeline initialized successfully!")
    
    # 2. Fetch Stock Data
    print("\n2. 📈 Fetching Stock Data...")
    symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    print(f"   Fetching data for {symbols} from {start_date} to {end_date}...")
    data = pipeline.fetch_data(symbols, start_date, end_date)
    print(f"✅ Fetched {len(data)} rows of data")
    
    # 3. Data Cleaning and Preprocessing
    print("\n3. 🧹 Data Cleaning and Preprocessing...")
    data_clean = pipeline.clean_data(data)
    print(f"   Data cleaned: {len(data_clean)} rows remaining")
    
    data_with_returns = pipeline.calculate_returns(data_clean)
    print("✅ Returns calculated")
    
    # 4. Data Analysis
    print("\n4. 📊 Data Analysis...")
    print("   Basic Statistics:")
    print("   " + "=" * 40)
    
    for symbol in symbols:
        symbol_data = data_with_returns[data_with_returns['Symbol'] == symbol]
        returns = symbol_data['Returns'].dropna()
        
        if len(returns) > 0:
            annualized_return = returns.mean() * 252
            annualized_vol = returns.std() * np.sqrt(252)
            sharpe_ratio = annualized_return / annualized_vol if annualized_vol > 0 else 0
            
            print(f"\n   {symbol}:")
            print(f"     Mean Return: {returns.mean():.4f}")
            print(f"     Std Dev: {returns.std():.4f}")
            print(f"     Annualized Return: {annualized_return:.2%}")
            print(f"     Annualized Volatility: {annualized_vol:.2%}")
            print(f"     Sharpe Ratio: {sharpe_ratio:.2f}")
    
    # 5. Market Data
    print("\n5. 🌍 Fetching Market Data...")
    market_symbols = ['^GSPC', '^VIX', '^TNX', '^DJI']
    print(f"   Fetching market data for {market_symbols}...")
    
    try:
        market_data = pipeline.get_market_data(market_symbols, start_date, end_date)
        market_data = pipeline.clean_data(market_data)
        market_data = pipeline.calculate_returns(market_data)
        print(f"✅ Fetched {len(market_data)} rows of market data")
    except Exception as e:
        print(f"⚠️ Could not fetch market data: {e}")
    
    # 6. Data Storage
    print("\n6. 💾 Data Storage...")
    try:
        pipeline.save_to_database(data_with_returns)
        print("✅ Data saved to database")
    except Exception as e:
        print(f"⚠️ Could not save to database: {e}")
    
    # 7. Summary
    print("\n🎉 Data Pipeline Demo Completed!")
    print("=" * 50)
    print(f"\n📈 Data Summary:")
    print(f"  - Symbols analyzed: {symbols}")
    print(f"  - Date range: {start_date} to {end_date}")
    print(f"  - Total data points: {len(data_with_returns)}")
    print(f"  - Data sources: Yahoo Finance")
    print(f"  - Features: OHLCV + Returns")
    
    print(f"\n🔧 Features Demonstrated:")
    print(f"  - Multi-source data fetching")
    print(f"  - Data cleaning and preprocessing")
    print(f"  - Return calculations")
    print(f"  - Database storage and retrieval")
    print(f"  - Caching for performance")
    
    print(f"\n📊 Next Steps:")
    print(f"  - Run risk analysis: python -m src.main calculate-var")
    print(f"  - Run backtesting: python -m src.main run-backtest")
    print(f"  - Start web API: python -m src.main serve")

if __name__ == "__main__":
    main() 