"""
Risk Models for Quantitative Finance

This module implements various risk models and mathematical computations
commonly used in quantitative finance and risk management.
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from arch import arch_model
import warnings
from typing import Dict, List, Tuple, Optional, Union
import logging

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class RiskModels:
    """
    Comprehensive risk modeling framework.
    
    Features:
    - Value at Risk (VaR) calculations
    - Volatility modeling (GARCH, EWMA, realized volatility)
    - Principal Component Analysis (PCA)
    - Linear regression and factor models
    - Correlation and covariance analysis
    - Risk decomposition
    """
    
    def __init__(self):
        """Initialize the risk models."""
        self.scaler = StandardScaler()
        self.pca_model = None
        self.factor_model = None
    
    def calculate_var(self, 
                     data: pd.DataFrame, 
                     confidence_level: float = 0.95,
                     method: str = 'historical',
                     window: int = 252,
                     portfolio_weights: Optional[List[float]] = None) -> Dict:
        """
        Calculate Value at Risk (VaR) using various methods.
        
        Args:
            data: DataFrame with returns data
            confidence_level: VaR confidence level (e.g., 0.95 for 95% VaR)
            method: VaR calculation method ('historical', 'parametric', 'monte_carlo')
            window: Rolling window for calculations
            portfolio_weights: Portfolio weights for multi-asset portfolios
            
        Returns:
            Dictionary with VaR results
        """
        if 'Returns' not in data.columns:
            raise ValueError("Data must contain 'Returns' column")
        
        results = {}
        
        if method == 'historical':
            results = self._calculate_historical_var(data, confidence_level, window, portfolio_weights)
        elif method == 'parametric':
            results = self._calculate_parametric_var(data, confidence_level, window, portfolio_weights)
        elif method == 'monte_carlo':
            results = self._calculate_monte_carlo_var(data, confidence_level, window, portfolio_weights)
        else:
            raise ValueError(f"Unsupported VaR method: {method}")
        
        return results
    
    def _calculate_historical_var(self, 
                                data: pd.DataFrame, 
                                confidence_level: float,
                                window: int,
                                portfolio_weights: Optional[List[float]] = None) -> Dict:
        """Calculate historical VaR."""
        if portfolio_weights is not None:
            # Portfolio VaR
            portfolio_returns = self._calculate_portfolio_returns(data, portfolio_weights)
            var_values = portfolio_returns.rolling(window=window).quantile(1 - confidence_level)
        else:
            # Individual asset VaR
            var_values = data.groupby('Symbol')['Returns'].rolling(window=window).quantile(1 - confidence_level)
        
        return {
            'method': 'historical',
            'confidence_level': confidence_level,
            'window': window,
            'var_values': var_values,
            'current_var': var_values.iloc[-1] if len(var_values) > 0 else None
        }
    
    def _calculate_parametric_var(self, 
                                data: pd.DataFrame, 
                                confidence_level: float,
                                window: int,
                                portfolio_weights: Optional[List[float]] = None) -> Dict:
        """Calculate parametric VaR assuming normal distribution."""
        if portfolio_weights is not None:
            portfolio_returns = self._calculate_portfolio_returns(data, portfolio_weights)
            rolling_mean = portfolio_returns.rolling(window=window).mean()
            rolling_std = portfolio_returns.rolling(window=window).std()
        else:
            rolling_mean = data.groupby('Symbol')['Returns'].rolling(window=window).mean()
            rolling_std = data.groupby('Symbol')['Returns'].rolling(window=window).std()
        
        # Z-score for confidence level
        z_score = stats.norm.ppf(1 - confidence_level)
        var_values = rolling_mean + z_score * rolling_std
        
        return {
            'method': 'parametric',
            'confidence_level': confidence_level,
            'window': window,
            'var_values': var_values,
            'current_var': var_values.iloc[-1] if len(var_values) > 0 else None,
            'z_score': z_score
        }
    
    def _calculate_monte_carlo_var(self, 
                                 data: pd.DataFrame, 
                                 confidence_level: float,
                                 window: int,
                                 portfolio_weights: Optional[List[float]] = None,
                                 n_simulations: int = 10000) -> Dict:
        """Calculate VaR using Monte Carlo simulation."""
        if portfolio_weights is not None:
            portfolio_returns = self._calculate_portfolio_returns(data, portfolio_weights)
            returns = portfolio_returns.dropna()
        else:
            # Use first symbol for simplicity
            symbol = data['Symbol'].iloc[0]
            returns = data[data['Symbol'] == symbol]['Returns'].dropna()
        
        # Estimate parameters
        mu = returns.mean()
        sigma = returns.std()
        
        # Generate simulations
        np.random.seed(42)  # For reproducibility
        simulated_returns = np.random.normal(mu, sigma, n_simulations)
        
        # Calculate VaR
        var_value = np.percentile(simulated_returns, (1 - confidence_level) * 100)
        
        return {
            'method': 'monte_carlo',
            'confidence_level': confidence_level,
            'n_simulations': n_simulations,
            'var_value': var_value,
            'simulated_returns': simulated_returns
        }
    
    def _calculate_portfolio_returns(self, data: pd.DataFrame, weights: List[float]) -> pd.Series:
        """Calculate portfolio returns given weights."""
        symbols = data['Symbol'].unique()
        if len(symbols) != len(weights):
            raise ValueError("Number of symbols must match number of weights")
        
        # Pivot data to wide format
        returns_matrix = data.pivot(index='Date', columns='Symbol', values='Returns')
        
        # Calculate weighted portfolio returns
        portfolio_returns = (returns_matrix * weights).sum(axis=1)
        return portfolio_returns
    
    def calculate_volatility(self, 
                           data: pd.DataFrame, 
                           method: str = 'rolling',
                           window: int = 252,
                           decay_factor: float = 0.94) -> Dict:
        """
        Calculate volatility using various methods.
        
        Args:
            data: DataFrame with returns data
            method: Volatility calculation method ('rolling', 'ewma', 'garch', 'realized')
            window: Rolling window for calculations
            decay_factor: Decay factor for EWMA
            
        Returns:
            Dictionary with volatility results
        """
        if 'Returns' not in data.columns:
            raise ValueError("Data must contain 'Returns' column")
        
        results = {}
        
        if method == 'rolling':
            results = self._calculate_rolling_volatility(data, window)
        elif method == 'ewma':
            results = self._calculate_ewma_volatility(data, decay_factor)
        elif method == 'garch':
            results = self._calculate_garch_volatility(data)
        elif method == 'realized':
            results = self._calculate_realized_volatility(data, window)
        else:
            raise ValueError(f"Unsupported volatility method: {method}")
        
        return results
    
    def _calculate_rolling_volatility(self, data: pd.DataFrame, window: int) -> Dict:
        """Calculate rolling volatility."""
        volatility = data.groupby('Symbol')['Returns'].rolling(window=window).std() * np.sqrt(252)
        
        return {
            'method': 'rolling',
            'window': window,
            'volatility': volatility,
            'current_volatility': volatility.iloc[-1] if len(volatility) > 0 else None
        }
    
    def _calculate_ewma_volatility(self, data: pd.DataFrame, decay_factor: float) -> Dict:
        """Calculate Exponentially Weighted Moving Average volatility."""
        volatility = data.groupby('Symbol')['Returns'].ewm(alpha=1-decay_factor).std() * np.sqrt(252)
        
        return {
            'method': 'ewma',
            'decay_factor': decay_factor,
            'volatility': volatility,
            'current_volatility': volatility.iloc[-1] if len(volatility) > 0 else None
        }
    
    def _calculate_garch_volatility(self, data: pd.DataFrame) -> Dict:
        """Calculate GARCH volatility."""
        results = {}
        
        for symbol in data['Symbol'].unique():
            symbol_returns = data[data['Symbol'] == symbol]['Returns'].dropna()
            
            if len(symbol_returns) > 50:  # Need sufficient data for GARCH
                try:
                    # Fit GARCH(1,1) model
                    model = arch_model(symbol_returns, vol='GARCH', p=1, q=1)
                    fitted_model = model.fit(disp='off')
                    
                    # Get conditional volatility
                    conditional_vol = fitted_model.conditional_volatility * np.sqrt(252)
                    
                    results[symbol] = {
                        'model': fitted_model,
                        'volatility': conditional_vol,
                        'current_volatility': conditional_vol.iloc[-1] if len(conditional_vol) > 0 else None
                    }
                except Exception as e:
                    logger.warning(f"Could not fit GARCH model for {symbol}: {e}")
                    results[symbol] = None
        
        return {
            'method': 'garch',
            'results': results
        }
    
    def _calculate_realized_volatility(self, data: pd.DataFrame, window: int) -> Dict:
        """Calculate realized volatility using high-frequency data approximation."""
        # For daily data, we'll use squared returns as approximation
        squared_returns = data.groupby('Symbol')['Returns'].rolling(window=window).apply(
            lambda x: np.sqrt(np.sum(x**2) / len(x)) * np.sqrt(252)
        )
        
        return {
            'method': 'realized',
            'window': window,
            'volatility': squared_returns,
            'current_volatility': squared_returns.iloc[-1] if len(squared_returns) > 0 else None
        }
    
    def perform_pca(self, 
                   data: pd.DataFrame, 
                   n_components: Optional[int] = None,
                   standardize: bool = True) -> Dict:
        """
        Perform Principal Component Analysis on returns data.
        
        Args:
            data: DataFrame with returns data
            n_components: Number of components to keep
            standardize: Whether to standardize the data
            
        Returns:
            Dictionary with PCA results
        """
        # Pivot data to wide format
        returns_matrix = data.pivot(index='Date', columns='Symbol', values='Returns')
        returns_matrix = returns_matrix.dropna()
        
        if standardize:
            X = self.scaler.fit_transform(returns_matrix)
        else:
            X = returns_matrix.values
        
        # Perform PCA
        self.pca_model = PCA(n_components=n_components)
        pca_result = self.pca_model.fit_transform(X)
        
        # Create results DataFrame
        pca_df = pd.DataFrame(
            pca_result,
            index=returns_matrix.index,
            columns=[f'PC{i+1}' for i in range(pca_result.shape[1])]
        )
        
        return {
            'pca_model': self.pca_model,
            'components': self.pca_model.components_,
            'explained_variance_ratio': self.pca_model.explained_variance_ratio_,
            'cumulative_variance_ratio': np.cumsum(self.pca_model.explained_variance_ratio_),
            'pca_data': pca_df,
            'original_data': returns_matrix,
            'feature_names': returns_matrix.columns.tolist()
        }
    
    def fit_factor_model(self, 
                        data: pd.DataFrame, 
                        factors: pd.DataFrame,
                        method: str = 'linear') -> Dict:
        """
        Fit a factor model to returns data.
        
        Args:
            data: DataFrame with asset returns
            factors: DataFrame with factor returns
            method: Model fitting method ('linear', 'robust')
            
        Returns:
            Dictionary with factor model results
        """
        # Prepare data
        asset_returns = data.pivot(index='Date', columns='Symbol', values='Returns')
        
        # Align dates
        common_dates = asset_returns.index.intersection(factors.index)
        asset_returns = asset_returns.loc[common_dates]
        factors = factors.loc[common_dates]
        
        # Add constant term
        factors_with_constant = sm.add_constant(factors)
        
        results = {}
        
        for asset in asset_returns.columns:
            asset_data = asset_returns[asset].dropna()
            common_dates = asset_data.index.intersection(factors_with_constant.index)
            
            if len(common_dates) > 10:  # Need sufficient data
                y = asset_data.loc[common_dates]
                X = factors_with_constant.loc[common_dates]
                
                if method == 'linear':
                    model = sm.OLS(y, X).fit()
                elif method == 'robust':
                    model = sm.RLM(y, X).fit()
                else:
                    raise ValueError(f"Unsupported method: {method}")
                
                results[asset] = {
                    'model': model,
                    'coefficients': model.params,
                    'p_values': model.pvalues,
                    'r_squared': model.rsquared,
                    'residuals': model.resid,
                    'fitted_values': model.fittedvalues
                }
        
        self.factor_model = results
        return results
    
    def calculate_correlation_matrix(self, data: pd.DataFrame, method: str = 'pearson') -> pd.DataFrame:
        """
        Calculate correlation matrix for returns data.
        
        Args:
            data: DataFrame with returns data
            method: Correlation method ('pearson', 'spearman', 'kendall')
            
        Returns:
            Correlation matrix
        """
        returns_matrix = data.pivot(index='Date', columns='Symbol', values='Returns')
        return returns_matrix.corr(method=method)
    
    def calculate_covariance_matrix(self, 
                                  data: pd.DataFrame, 
                                  method: str = 'sample',
                                  window: int = 252) -> pd.DataFrame:
        """
        Calculate covariance matrix for returns data.
        
        Args:
            data: DataFrame with returns data
            method: Covariance estimation method ('sample', 'ewma', 'shrinkage')
            window: Rolling window for calculations
            
        Returns:
            Covariance matrix
        """
        returns_matrix = data.pivot(index='Date', columns='Symbol', values='Returns')
        
        if method == 'sample':
            return returns_matrix.cov()
        elif method == 'ewma':
            return returns_matrix.ewm(span=window).cov()
        elif method == 'shrinkage':
            # Implement shrinkage estimator (Ledoit-Wolf)
            sample_cov = returns_matrix.cov()
            # Simple shrinkage to identity matrix
            shrinkage_target = np.eye(sample_cov.shape[0]) * np.trace(sample_cov) / sample_cov.shape[0]
            shrinkage_factor = 0.1  # Could be estimated
            return (1 - shrinkage_factor) * sample_cov + shrinkage_factor * shrinkage_target
        else:
            raise ValueError(f"Unsupported covariance method: {method}")
    
    def calculate_beta(self, 
                      asset_returns: pd.Series, 
                      market_returns: pd.Series,
                      method: str = 'ols') -> Dict:
        """
        Calculate beta relative to market returns.
        
        Args:
            asset_returns: Asset return series
            market_returns: Market return series
            method: Beta calculation method ('ols', 'robust')
            
        Returns:
            Dictionary with beta results
        """
        # Align data
        common_dates = asset_returns.index.intersection(market_returns.index)
        asset_data = asset_returns.loc[common_dates]
        market_data = market_returns.loc[common_dates]
        
        # Add constant for intercept
        X = sm.add_constant(market_data)
        y = asset_data
        
        if method == 'ols':
            model = sm.OLS(y, X).fit()
        elif method == 'robust':
            model = sm.RLM(y, X).fit()
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        return {
            'beta': model.params[1],  # Market coefficient
            'alpha': model.params[0],  # Intercept
            'r_squared': model.rsquared,
            'p_value': model.pvalues[1],
            'model': model,
            'residuals': model.resid
        }
    
    def calculate_sharpe_ratio(self, 
                              returns: pd.Series, 
                              risk_free_rate: float = 0.02,
                              annualization_factor: int = 252) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns: Return series
            risk_free_rate: Annual risk-free rate
            annualization_factor: Factor to annualize returns and volatility
            
        Returns:
            Sharpe ratio
        """
        excess_returns = returns - risk_free_rate / annualization_factor
        return np.sqrt(annualization_factor) * excess_returns.mean() / returns.std()
    
    def calculate_max_drawdown(self, returns: pd.Series) -> Dict:
        """
        Calculate maximum drawdown and related metrics.
        
        Args:
            returns: Return series
            
        Returns:
            Dictionary with drawdown metrics
        """
        # Calculate cumulative returns
        cumulative_returns = (1 + returns).cumprod()
        
        # Calculate running maximum
        running_max = cumulative_returns.expanding().max()
        
        # Calculate drawdown
        drawdown = (cumulative_returns - running_max) / running_max
        
        # Find maximum drawdown
        max_drawdown = drawdown.min()
        max_drawdown_date = drawdown.idxmin()
        
        # Find recovery date
        recovery_date = None
        if max_drawdown_date is not None:
            peak_value = running_max.loc[max_drawdown_date]
            recovery_mask = cumulative_returns[max_drawdown_date:] >= peak_value
            if recovery_mask.any():
                recovery_date = recovery_mask.idxmax()
        
        return {
            'max_drawdown': max_drawdown,
            'max_drawdown_date': max_drawdown_date,
            'recovery_date': recovery_date,
            'drawdown_series': drawdown,
            'cumulative_returns': cumulative_returns
        }
    
    def calculate_var_decomposition(self, 
                                  portfolio_weights: List[float],
                                  covariance_matrix: pd.DataFrame,
                                  confidence_level: float = 0.95) -> Dict:
        """
        Decompose portfolio VaR into individual asset contributions.
        
        Args:
            portfolio_weights: Portfolio weights
            covariance_matrix: Asset covariance matrix
            confidence_level: VaR confidence level
            
        Returns:
            Dictionary with VaR decomposition
        """
        weights = np.array(portfolio_weights)
        
        # Calculate portfolio variance
        portfolio_variance = weights.T @ covariance_matrix.values @ weights
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        # Calculate VaR
        z_score = stats.norm.ppf(1 - confidence_level)
        portfolio_var = z_score * portfolio_volatility
        
        # Calculate marginal VaR
        marginal_var = z_score * (covariance_matrix.values @ weights) / portfolio_volatility
        
        # Calculate component VaR
        component_var = weights * marginal_var
        
        # Calculate percentage contribution
        percentage_contribution = component_var / portfolio_var
        
        return {
            'portfolio_var': portfolio_var,
            'portfolio_volatility': portfolio_volatility,
            'marginal_var': marginal_var,
            'component_var': component_var,
            'percentage_contribution': percentage_contribution,
            'asset_names': covariance_matrix.index.tolist()
        } 