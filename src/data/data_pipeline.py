"""
Data Pipeline for Risk Engine

This module handles data sourcing, cleaning, and processing from multiple
financial data sources including Yahoo Finance, FRED, and Quandl.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import pandas_datareader as pdr
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Union
import logging
from pathlib import Path
import sqlite3
from sqlalchemy import create_engine, text
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPipeline:
    """
    Comprehensive data pipeline for financial data sourcing and processing.
    
    Features:
    - Multi-source data fetching (Yahoo Finance, FRED, Quandl)
    - Data cleaning and preprocessing
    - Caching and storage
    - Real-time and historical data support
    """
    
    def __init__(self, cache_dir: str = "data/cache", db_path: str = "data/risk_engine.db"):
        """
        Initialize the data pipeline.
        
        Args:
            cache_dir: Directory for caching data
            db_path: Path to SQLite database
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.db_path = db_path
        self.engine = create_engine(f"sqlite:///{db_path}")
        self._init_database()
        
        # Data sources configuration
        self.sources = {
            'yahoo': self._fetch_yahoo_data,
            'fred': self._fetch_fred_data,
            'quandl': self._fetch_quandl_data
        }
    
    def _init_database(self):
        """Initialize the database with required tables."""
        with self.engine.connect() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS price_data (
                    symbol TEXT,
                    date DATE,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume INTEGER,
                    source TEXT,
                    PRIMARY KEY (symbol, date, source)
                )
            """))
            
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS fundamental_data (
                    symbol TEXT,
                    date DATE,
                    metric TEXT,
                    value REAL,
                    source TEXT,
                    PRIMARY KEY (symbol, date, metric, source)
                )
            """))
            
            conn.commit()
    
    def fetch_data(self, 
                   symbols: Union[str, List[str]], 
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None,
                   source: str = 'yahoo',
                   **kwargs) -> pd.DataFrame:
        """
        Fetch financial data for given symbols.
        
        Args:
            symbols: Stock symbols or list of symbols
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            source: Data source ('yahoo', 'fred', 'quandl')
            **kwargs: Additional arguments for specific data sources
            
        Returns:
            DataFrame with financial data
        """
        if isinstance(symbols, str):
            symbols = [symbols]
        
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        logger.info(f"Fetching data for {symbols} from {start_date} to {end_date}")
        
        # Check cache first
        cached_data = self._get_cached_data(symbols, start_date, end_date, source)
        if cached_data is not None:
            logger.info("Using cached data")
            return cached_data
        
        # Fetch from source
        if source in self.sources:
            data = self.sources[source](symbols, start_date, end_date, **kwargs)
            self._cache_data(data, symbols, start_date, end_date, source)
            return data
        else:
            raise ValueError(f"Unsupported data source: {source}")
    
    def _fetch_yahoo_data(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        """Fetch data from Yahoo Finance."""
        try:
            # Download data for all symbols
            data = yf.download(symbols, start=start_date, end=end_date, progress=False)
            
            logger.info(f"Downloaded data shape: {data.shape}")
            logger.info(f"Data columns: {data.columns}")
            
            # Handle single symbol vs multiple symbols
            if len(symbols) == 1:
                # Single symbol - data is already in the right format
                data = data.reset_index()
                data['Symbol'] = symbols[0]
                data['Source'] = 'yahoo'
                
                # Ensure column names are strings, not tuples
                new_columns = []
                for col in data.columns:
                    if isinstance(col, tuple):
                        # For single symbol, just use the first part of the tuple
                        new_columns.append(col[0])
                    else:
                        new_columns.append(col)
                data.columns = new_columns
                
                return data
            else:
                # Multiple symbols - data has multi-index columns
                data = data.reset_index()
                
                # Melt the data to long format
                melted_data = []
                for symbol in symbols:
                    try:
                        # Extract data for this symbol using loc
                        symbol_data = data.loc[:, (slice(None), symbol)].copy()
                        symbol_data.columns = symbol_data.columns.get_level_values(0)  # Get first level
                        
                        # Add the Date column back
                        symbol_data['Date'] = data['Date']
                        symbol_data['Symbol'] = symbol
                        symbol_data['Source'] = 'yahoo'
                        melted_data.append(symbol_data)
                        
                    except Exception as e:
                        logger.warning(f"Could not process data for {symbol}: {e}")
                        continue
                
                if melted_data:
                    result = pd.concat(melted_data, ignore_index=True)
                    return result
                else:
                    raise ValueError("No data could be processed for any symbols")
            
        except Exception as e:
            logger.error(f"Error fetching Yahoo Finance data: {e}")
            raise
    
    def _fetch_fred_data(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        """Fetch economic data from FRED."""
        try:
            data_list = []
            for symbol in symbols:
                try:
                    data = pdr.data.DataReader(symbol, 'fred', start_date, end_date)
                    data = data.reset_index()
                    data.columns = ['Date', 'Value']
                    data['Symbol'] = symbol
                    data['Source'] = 'fred'
                    data_list.append(data)
                except Exception as e:
                    logger.warning(f"Could not fetch FRED data for {symbol}: {e}")
                    continue
            
            if data_list:
                return pd.concat(data_list, ignore_index=True)
            else:
                raise ValueError("No FRED data could be fetched")
                
        except Exception as e:
            logger.error(f"Error fetching FRED data: {e}")
            raise
    
    def _fetch_quandl_data(self, symbols: List[str], start_date: str, end_date: str, **kwargs) -> pd.DataFrame:
        """Fetch data from Quandl (now part of Nasdaq Data Link)."""
        try:
            import quandl
            quandl.ApiConfig.api_key = os.getenv('QUANDL_API_KEY', '')
            
            data_list = []
            for symbol in symbols:
                try:
                    data = quandl.get(symbol, start_date=start_date, end_date=end_date)
                    data = data.reset_index()
                    data['Symbol'] = symbol
                    data['Source'] = 'quandl'
                    data_list.append(data)
                except Exception as e:
                    logger.warning(f"Could not fetch Quandl data for {symbol}: {e}")
                    continue
            
            if data_list:
                return pd.concat(data_list, ignore_index=True)
            else:
                raise ValueError("No Quandl data could be fetched")
                
        except Exception as e:
            logger.error(f"Error fetching Quandl data: {e}")
            raise
    
    def _get_cached_data(self, symbols: List[str], start_date: str, end_date: str, source: str) -> Optional[pd.DataFrame]:
        """Retrieve cached data if available."""
        cache_file = self.cache_dir / f"{source}_{'_'.join(symbols)}_{start_date}_{end_date}.parquet"
        
        if cache_file.exists():
            try:
                data = pd.read_parquet(cache_file)
                # Convert string column names back to proper format if needed
                if len(data.columns) > 0 and isinstance(data.columns[0], str):
                    # Check if the first column looks like a tuple string
                    if data.columns[0].startswith("('") and data.columns[0].endswith("')"):
                        # Convert string representations back to proper column names
                        new_columns = []
                        for col in data.columns:
                            if col.startswith("('") and col.endswith("')"):
                                # Parse the tuple string
                                try:
                                    # Extract the actual column name from the tuple string
                                    if "('Date', '')" in col:
                                        new_columns.append('Date')
                                    elif "('Symbol', '')" in col:
                                        new_columns.append('Symbol')
                                    elif "('Source', '')" in col:
                                        new_columns.append('Source')
                                    elif "('Close'," in col:
                                        new_columns.append('Close')
                                    elif "('High'," in col:
                                        new_columns.append('High')
                                    elif "('Low'," in col:
                                        new_columns.append('Low')
                                    elif "('Open'," in col:
                                        new_columns.append('Open')
                                    elif "('Volume'," in col:
                                        new_columns.append('Volume')
                                    else:
                                        new_columns.append(col)
                                except:
                                    new_columns.append(col)
                            else:
                                new_columns.append(col)
                        data.columns = new_columns
                
                # Check if data is recent (within 1 hour for daily data)
                if datetime.now().timestamp() - cache_file.stat().st_mtime < 3600:
                    return data
            except Exception as e:
                logger.warning(f"Error reading cache file: {e}")
        
        return None
    
    def _cache_data(self, data: pd.DataFrame, symbols: List[str], start_date: str, end_date: str, source: str):
        """Cache data to disk."""
        cache_file = self.cache_dir / f"{source}_{'_'.join(symbols)}_{start_date}_{end_date}.parquet"
        try:
            # Ensure column names are strings, not tuples
            data_to_cache = data.copy()
            new_columns = []
            for col in data_to_cache.columns:
                if isinstance(col, tuple):
                    # Convert tuple to string representation
                    new_columns.append(str(col))
                else:
                    new_columns.append(col)
            data_to_cache.columns = new_columns
            
            data_to_cache.to_parquet(cache_file, index=False)
            logger.info(f"Data cached to {cache_file}")
        except Exception as e:
            logger.warning(f"Error caching data: {e}")
    
    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess financial data.
        
        Args:
            data: Raw financial data
            
        Returns:
            Cleaned DataFrame
        """
        if data.empty:
            return data
        
        # Remove duplicates
        data = data.drop_duplicates()
        
        # Handle missing values
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        data[numeric_columns] = data[numeric_columns].fillna(method='ffill')
        
        # Remove rows with all NaN values
        data = data.dropna(how='all')
        
        # Ensure date column is datetime
        if 'Date' in data.columns:
            data['Date'] = pd.to_datetime(data['Date'])
        
        # Sort by date
        if 'Date' in data.columns:
            data = data.sort_values(['Symbol', 'Date']).reset_index(drop=True)
        
        return data
    
    def calculate_returns(self, data: pd.DataFrame, method: str = 'log') -> pd.DataFrame:
        """
        Calculate returns from price data.
        
        Args:
            data: Price data DataFrame
            method: Return calculation method ('log' or 'simple')
            
        Returns:
            DataFrame with returns
        """
        if 'Close' not in data.columns:
            raise ValueError("Data must contain 'Close' column")
        
        result = data.copy()
        
        for symbol in result['Symbol'].unique():
            symbol_data = result[result['Symbol'] == symbol].copy()
            symbol_data = symbol_data.sort_values('Date')
            
            if method == 'log':
                symbol_data['Returns'] = np.log(symbol_data['Close'] / symbol_data['Close'].shift(1))
            else:  # simple returns
                symbol_data['Returns'] = (symbol_data['Close'] - symbol_data['Close'].shift(1)) / symbol_data['Close'].shift(1)
            
            # Update the returns in the original dataframe
            mask = result['Symbol'] == symbol
            result.loc[mask, 'Returns'] = symbol_data['Returns'].values
        
        return result
    
    def get_market_data(self, symbols: List[str] = None, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Get market data for common indices and benchmarks.
        
        Args:
            symbols: List of market symbols (default: common indices)
            start_date: Start date
            end_date: End date
            
        Returns:
            Market data DataFrame
        """
        if symbols is None:
            symbols = ['^GSPC', '^VIX', '^TNX', '^DJI']  # S&P 500, VIX, 10Y Treasury, Dow Jones
        
        return self.fetch_data(symbols, start_date, end_date, source='yahoo')
    
    def save_to_database(self, data: pd.DataFrame, table_name: str = 'price_data'):
        """
        Save data to SQLite database.
        
        Args:
            data: DataFrame to save
            table_name: Target table name
        """
        try:
            data.to_sql(table_name, self.engine, if_exists='append', index=False)
            logger.info(f"Data saved to {table_name} table")
        except Exception as e:
            logger.error(f"Error saving to database: {e}")
            raise
    
    def load_from_database(self, symbols: List[str] = None, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Load data from SQLite database.
        
        Args:
            symbols: Filter by symbols
            start_date: Filter by start date
            end_date: Filter by end date
            
        Returns:
            DataFrame from database
        """
        query = "SELECT * FROM price_data WHERE 1=1"
        params = {}
        
        if symbols:
            placeholders = ','.join(['?' for _ in symbols])
            query += f" AND symbol IN ({placeholders})"
            params.update({f'param_{i}': symbol for i, symbol in enumerate(symbols)})
        
        if start_date:
            query += " AND date >= ?"
            params['start_date'] = start_date
        
        if end_date:
            query += " AND date <= ?"
            params['end_date'] = end_date
        
        try:
            with self.engine.connect() as conn:
                result = pd.read_sql(query, conn, params=params)
            return result
        except Exception as e:
            logger.error(f"Error loading from database: {e}")
            raise 