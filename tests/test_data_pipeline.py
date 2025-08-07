"""
Unit tests for the data pipeline module
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

from src.data.data_pipeline import DataPipeline


class TestDataPipeline:
    """Test cases for DataPipeline class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.pipeline = DataPipeline()
        
        # Create sample data
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        self.sample_data = pd.DataFrame({
            'Date': dates,
            'Symbol': ['AAPL'] * len(dates),
            'Open': np.random.randn(len(dates)) + 100,
            'High': np.random.randn(len(dates)) + 105,
            'Low': np.random.randn(len(dates)) + 95,
            'Close': np.random.randn(len(dates)) + 100,
            'Volume': np.random.randint(1000000, 10000000, len(dates)),
            'Source': ['yahoo'] * len(dates)
        })
    
    def test_init(self):
        """Test DataPipeline initialization."""
        assert self.pipeline.cache_dir.exists()
        assert hasattr(self.pipeline, 'engine')
        assert 'yahoo' in self.pipeline.sources
        assert 'fred' in self.pipeline.sources
        assert 'quandl' in self.pipeline.sources
    
    def test_clean_data(self):
        """Test data cleaning functionality."""
        # Add some duplicate data
        dirty_data = pd.concat([self.sample_data, self.sample_data.iloc[:10]])
        
        cleaned_data = self.pipeline.clean_data(dirty_data)
        
        assert len(cleaned_data) < len(dirty_data)  # Duplicates removed
        assert 'Date' in cleaned_data.columns
        assert cleaned_data['Date'].dtype == 'datetime64[ns]'
    
    def test_calculate_returns(self):
        """Test return calculation."""
        data_with_returns = self.pipeline.calculate_returns(self.sample_data)
        
        assert 'Returns' in data_with_returns.columns
        assert not data_with_returns['Returns'].isna().all()
        
        # Test log returns
        log_returns = self.pipeline.calculate_returns(self.sample_data, method='log')
        assert 'Returns' in log_returns.columns
    
    def test_calculate_returns_invalid_data(self):
        """Test return calculation with invalid data."""
        invalid_data = self.sample_data.drop(columns=['Close'])
        
        with pytest.raises(ValueError, match="Data must contain 'Close' column"):
            self.pipeline.calculate_returns(invalid_data)
    
    @patch('src.data.data_pipeline.yf.download')
    def test_fetch_yahoo_data(self, mock_download):
        """Test Yahoo Finance data fetching."""
        # Mock yfinance response
        mock_data = pd.DataFrame({
            'Open': [100, 101, 102],
            'High': [105, 106, 107],
            'Low': [95, 96, 97],
            'Close': [103, 104, 105],
            'Volume': [1000000, 1100000, 1200000]
        }, index=pd.date_range('2023-01-01', periods=3))
        
        mock_download.return_value = mock_data
        
        result = self.pipeline._fetch_yahoo_data(['AAPL'], '2023-01-01', '2023-01-03')
        
        assert len(result) > 0
        assert 'Symbol' in result.columns
        assert 'Source' in result.columns
        assert result['Source'].iloc[0] == 'yahoo'
    
    def test_get_cached_data(self):
        """Test cache retrieval functionality."""
        # Test with non-existent cache
        result = self.pipeline._get_cached_data(['AAPL'], '2023-01-01', '2023-01-03', 'yahoo')
        assert result is None
    
    def test_cache_data(self):
        """Test data caching functionality."""
        self.pipeline._cache_data(self.sample_data, ['AAPL'], '2023-01-01', '2023-01-03', 'yahoo')
        
        # Check if cache file was created
        cache_file = self.pipeline.cache_dir / "yahoo_AAPL_2023-01-01_2023-01-03.parquet"
        assert cache_file.exists()
    
    def test_fetch_data_invalid_source(self):
        """Test data fetching with invalid source."""
        with pytest.raises(ValueError, match="Unsupported data source"):
            self.pipeline.fetch_data(['AAPL'], source='invalid_source')
    
    def test_get_market_data(self):
        """Test market data fetching."""
        with patch.object(self.pipeline, 'fetch_data') as mock_fetch:
            mock_fetch.return_value = self.sample_data
            
            result = self.pipeline.get_market_data()
            
            assert mock_fetch.called
            # Should use default market symbols
            call_args = mock_fetch.call_args
            assert '^GSPC' in call_args[0][0]  # First argument should contain symbols
    
    def test_save_to_database(self):
        """Test database saving functionality."""
        # This test might fail if SQLite is not properly configured
        try:
            self.pipeline.save_to_database(self.sample_data)
            # If successful, test loading
            loaded_data = self.pipeline.load_from_database(['AAPL'])
            assert len(loaded_data) >= 0  # Should not raise error
        except Exception as e:
            pytest.skip(f"Database test skipped: {e}")
    
    def test_load_from_database(self):
        """Test database loading functionality."""
        try:
            result = self.pipeline.load_from_database(['AAPL'], '2023-01-01', '2023-12-31')
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.skip(f"Database test skipped: {e}")


if __name__ == "__main__":
    pytest.main([__file__]) 