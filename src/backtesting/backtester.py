"""
Backtesting Framework for Risk Engine

This module provides a comprehensive backtesting framework for evaluating
trading strategies and risk management approaches.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Union, Tuple
import logging
from abc import ABC, abstractmethod
import warnings

from ..models.risk_models import RiskModels

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class Strategy(ABC):
    """
    Abstract base class for trading strategies.
    
    All strategies must implement the generate_signals method.
    """
    
    def __init__(self, name: str):
        """
        Initialize strategy.
        
        Args:
            name: Strategy name
        """
        self.name = name
        self.positions = None
        self.signals = None
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals from data.
        
        Args:
            data: DataFrame with price/return data
            
        Returns:
            DataFrame with signals (1 for long, -1 for short, 0 for neutral)
        """
        pass
    
    def __str__(self):
        return f"Strategy({self.name})"


class BuyAndHoldStrategy(Strategy):
    """Simple buy and hold strategy."""
    
    def __init__(self):
        super().__init__("Buy and Hold")
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate buy and hold signals."""
        signals = data.copy()
        signals['Signal'] = 1  # Always long
        return signals


class MovingAverageStrategy(Strategy):
    """Moving average crossover strategy."""
    
    def __init__(self, short_window: int = 20, long_window: int = 50):
        """
        Initialize moving average strategy.
        
        Args:
            short_window: Short moving average window
            long_window: Long moving average window
        """
        super().__init__(f"Moving Average ({short_window}/{long_window})")
        self.short_window = short_window
        self.long_window = long_window
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on moving average crossover."""
        signals = data.copy()
        
        # Calculate moving averages
        signals['MA_Short'] = signals.groupby('Symbol')['Close'].rolling(
            window=self.short_window).mean().reset_index(0, drop=True)
        signals['MA_Long'] = signals.groupby('Symbol')['Close'].rolling(
            window=self.long_window).mean().reset_index(0, drop=True)
        
        # Generate signals
        signals['Signal'] = 0
        signals.loc[signals['MA_Short'] > signals['MA_Long'], 'Signal'] = 1  # Long
        signals.loc[signals['MA_Short'] < signals['MA_Long'], 'Signal'] = -1  # Short
        
        return signals


class MeanReversionStrategy(Strategy):
    """Mean reversion strategy based on Bollinger Bands."""
    
    def __init__(self, window: int = 20, std_dev: float = 2.0):
        """
        Initialize mean reversion strategy.
        
        Args:
            window: Rolling window for calculations
            std_dev: Standard deviation multiplier for bands
        """
        super().__init__(f"Mean Reversion (BB {window}, {std_dev}σ)")
        self.window = window
        self.std_dev = std_dev
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on Bollinger Bands."""
        signals = data.copy()
        
        # Calculate Bollinger Bands
        signals['MA'] = signals.groupby('Symbol')['Close'].rolling(
            window=self.window).mean().reset_index(0, drop=True)
        signals['STD'] = signals.groupby('Symbol')['Close'].rolling(
            window=self.window).std().reset_index(0, drop=True)
        
        signals['Upper_Band'] = signals['MA'] + self.std_dev * signals['STD']
        signals['Lower_Band'] = signals['MA'] - self.std_dev * signals['STD']
        
        # Generate signals
        signals['Signal'] = 0
        signals.loc[signals['Close'] < signals['Lower_Band'], 'Signal'] = 1  # Buy
        signals.loc[signals['Close'] > signals['Upper_Band'], 'Signal'] = -1  # Sell
        
        return signals


class MomentumStrategy(Strategy):
    """Momentum strategy based on relative strength."""
    
    def __init__(self, lookback_period: int = 20, threshold: float = 0.0):
        """
        Initialize momentum strategy.
        
        Args:
            lookback_period: Period for momentum calculation
            threshold: Threshold for signal generation
        """
        super().__init__(f"Momentum ({lookback_period} days)")
        self.lookback_period = lookback_period
        self.threshold = threshold
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on momentum."""
        signals = data.copy()
        
        # Calculate momentum (rate of change)
        signals['Momentum'] = signals.groupby('Symbol')['Close'].pct_change(
            periods=self.lookback_period)
        
        # Generate signals
        signals['Signal'] = 0
        signals.loc[signals['Momentum'] > self.threshold, 'Signal'] = 1  # Long
        signals.loc[signals['Momentum'] < -self.threshold, 'Signal'] = -1  # Short
        
        return signals


class Backtester:
    """
    Comprehensive backtesting framework.
    
    Features:
    - Multiple strategy support
    - Performance metrics calculation
    - Risk analysis
    - Transaction cost modeling
    - Portfolio rebalancing
    """
    
    def __init__(self, 
                 initial_capital: float = 100000,
                 transaction_cost: float = 0.001,
                 slippage: float = 0.0005):
        """
        Initialize backtester.
        
        Args:
            initial_capital: Initial portfolio value
            transaction_cost: Transaction cost as percentage
            slippage: Slippage cost as percentage
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.risk_models = RiskModels()
        
        # Results storage
        self.portfolio_values = None
        self.positions = None
        self.trades = None
        self.performance_metrics = None
    
    def run_backtest(self, 
                    data: pd.DataFrame,
                    strategy: Union[Strategy, str],
                    start_date: Optional[str] = None,
                    end_date: Optional[str] = None,
                    rebalance_frequency: str = 'daily') -> Dict:
        """
        Run backtest for a given strategy.
        
        Args:
            data: Price/return data
            strategy: Strategy object or strategy name
            start_date: Backtest start date
            end_date: Backtest end date
            rebalance_frequency: Portfolio rebalancing frequency
            
        Returns:
            Dictionary with backtest results
        """
        # Prepare data
        if start_date:
            data = data[data['Date'] >= start_date]
        if end_date:
            data = data[data['Date'] <= end_date]
        
        data = data.sort_values(['Symbol', 'Date']).reset_index(drop=True)
        
        # Initialize strategy
        if isinstance(strategy, str):
            strategy = self._get_strategy_by_name(strategy)
        
        # Generate signals
        signals = strategy.generate_signals(data)
        
        # Run backtest
        results = self._execute_backtest(signals, rebalance_frequency)
        
        # Calculate performance metrics
        performance = self._calculate_performance_metrics(results)
        
        # Store results
        self.portfolio_values = results['portfolio_values']
        self.positions = results['positions']
        self.trades = results['trades']
        self.performance_metrics = performance
        
        return {
            'strategy': strategy.name,
            'portfolio_values': results['portfolio_values'],
            'positions': results['positions'],
            'trades': results['trades'],
            'performance_metrics': performance,
            'signals': signals
        }
    
    def _get_strategy_by_name(self, strategy_name: str) -> Strategy:
        """Get strategy object by name."""
        strategies = {
            'buy_and_hold': BuyAndHoldStrategy(),
            'moving_average': MovingAverageStrategy(),
            'mean_reversion': MeanReversionStrategy(),
            'momentum': MomentumStrategy()
        }
        
        if strategy_name not in strategies:
            raise ValueError(f"Unknown strategy: {strategy_name}")
        
        return strategies[strategy_name]
    
    def _execute_backtest(self, signals: pd.DataFrame, rebalance_frequency: str) -> Dict:
        """Execute the backtest simulation."""
        # Initialize portfolio
        portfolio_value = self.initial_capital
        positions = {}
        trades = []
        portfolio_values = []
        
        # Get unique dates and symbols
        dates = signals['Date'].unique()
        symbols = signals['Symbol'].unique()
        
        # Initialize positions
        for symbol in symbols:
            positions[symbol] = 0.0
        
        for date in dates:
            date_data = signals[signals['Date'] == date]
            
            # Calculate current portfolio value
            current_value = portfolio_value
            for symbol in symbols:
                symbol_data = date_data[date_data['Symbol'] == symbol]
                if not symbol_data.empty:
                    price = symbol_data['Close'].iloc[0]
                    current_value += positions[symbol] * price
            
            # Rebalance portfolio
            if self._should_rebalance(date, rebalance_frequency, dates):
                new_positions = self._calculate_target_positions(
                    date_data, current_value, symbols)
                
                # Execute trades
                for symbol in symbols:
                    old_position = positions[symbol]
                    new_position = new_positions.get(symbol, 0.0)
                    
                    if abs(new_position - old_position) > 1e-6:  # Avoid tiny trades
                        symbol_data = date_data[date_data['Symbol'] == symbol]
                        if not symbol_data.empty:
                            price = symbol_data['Close'].iloc[0]
                            
                            # Calculate trade cost
                            trade_value = (new_position - old_position) * price
                            transaction_cost_amount = abs(trade_value) * self.transaction_cost
                            slippage_cost = abs(trade_value) * self.slippage
                            total_cost = transaction_cost_amount + slippage_cost
                            
                            # Update portfolio value
                            portfolio_value -= total_cost
                            
                            # Record trade
                            trades.append({
                                'Date': date,
                                'Symbol': symbol,
                                'Action': 'BUY' if new_position > old_position else 'SELL',
                                'Quantity': abs(new_position - old_position),
                                'Price': price,
                                'Value': trade_value,
                                'Cost': total_cost
                            })
                            
                            # Update position
                            positions[symbol] = new_position
            
            # Record portfolio value
            portfolio_values.append({
                'Date': date,
                'Portfolio_Value': current_value,
                'Cash': portfolio_value
            })
        
        return {
            'portfolio_values': pd.DataFrame(portfolio_values),
            'positions': positions,
            'trades': pd.DataFrame(trades) if trades else pd.DataFrame()
        }
    
    def _should_rebalance(self, current_date, frequency: str, all_dates: List) -> bool:
        """Check if portfolio should be rebalanced."""
        if frequency == 'daily':
            return True
        elif frequency == 'weekly':
            # Rebalance on Mondays
            return current_date.weekday() == 0
        elif frequency == 'monthly':
            # Rebalance on first day of month
            return current_date.day == 1
        else:
            return True
    
    def _calculate_target_positions(self, 
                                  date_data: pd.DataFrame, 
                                  portfolio_value: float,
                                  symbols: List[str]) -> Dict[str, float]:
        """Calculate target positions based on signals."""
        positions = {}
        
        # Get signals for current date
        signals_dict = {}
        for _, row in date_data.iterrows():
            signals_dict[row['Symbol']] = row['Signal']
        
        # Calculate equal-weighted positions
        active_signals = [s for s in signals_dict.values() if s != 0]
        if active_signals:
            position_size = portfolio_value / len(active_signals)
            
            for symbol in symbols:
                signal = signals_dict.get(symbol, 0)
                if signal != 0:
                    symbol_data = date_data[date_data['Symbol'] == symbol]
                    if not symbol_data.empty:
                        price = symbol_data['Close'].iloc[0]
                        positions[symbol] = (position_size / price) * signal
                    else:
                        positions[symbol] = 0.0
                else:
                    positions[symbol] = 0.0
        else:
            # No active signals, hold cash
            for symbol in symbols:
                positions[symbol] = 0.0
        
        return positions
    
    def _calculate_performance_metrics(self, results: Dict) -> Dict:
        """Calculate comprehensive performance metrics."""
        portfolio_values = results['portfolio_values']
        trades = results['trades']
        
        if portfolio_values.empty:
            return {}
        
        # Calculate returns
        portfolio_values = portfolio_values.sort_values('Date')
        portfolio_values['Returns'] = portfolio_values['Portfolio_Value'].pct_change()
        
        # Basic metrics
        total_return = (portfolio_values['Portfolio_Value'].iloc[-1] / 
                       portfolio_values['Portfolio_Value'].iloc[0]) - 1
        
        annualized_return = self._calculate_annualized_return(
            portfolio_values['Portfolio_Value'].iloc[0],
            portfolio_values['Portfolio_Value'].iloc[-1],
            len(portfolio_values)
        )
        
        volatility = portfolio_values['Returns'].std() * np.sqrt(252)
        
        # Risk metrics
        sharpe_ratio = self.risk_models.calculate_sharpe_ratio(
            portfolio_values['Returns'].dropna())
        
        max_drawdown = self.risk_models.calculate_max_drawdown(
            portfolio_values['Returns'].dropna())
        
        # VaR calculations - create a proper data structure
        var_data = portfolio_values[['Date', 'Returns']].copy()
        var_data['Symbol'] = 'PORTFOLIO'  # Add a dummy symbol for the risk model
        
        var_95 = self.risk_models.calculate_var(
            var_data,
            confidence_level=0.95,
            method='historical'
        )
        
        var_99 = self.risk_models.calculate_var(
            var_data,
            confidence_level=0.99,
            method='historical'
        )
        
        # Trading metrics
        num_trades = len(trades) if not trades.empty else 0
        total_trading_cost = trades['Cost'].sum() if not trades.empty else 0
        
        # Win rate
        if not trades.empty and 'Value' in trades.columns:
            profitable_trades = trades[trades['Value'] > 0]
            win_rate = len(profitable_trades) / len(trades) if len(trades) > 0 else 0
        else:
            win_rate = 0
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown['max_drawdown'],
            'max_drawdown_date': max_drawdown['max_drawdown_date'],
            'var_95': var_95.get('current_var'),
            'var_99': var_99.get('current_var'),
            'num_trades': num_trades,
            'total_trading_cost': total_trading_cost,
            'win_rate': win_rate,
            'calmar_ratio': annualized_return / abs(max_drawdown['max_drawdown']) if max_drawdown['max_drawdown'] != 0 else 0,
            'sortino_ratio': self._calculate_sortino_ratio(portfolio_values['Returns'].dropna()),
            'information_ratio': self._calculate_information_ratio(portfolio_values['Returns'].dropna())
        }
    
    def _calculate_annualized_return(self, 
                                   initial_value: float, 
                                   final_value: float, 
                                   num_periods: int) -> float:
        """Calculate annualized return."""
        if num_periods <= 1:
            return 0.0
        
        total_return = (final_value / initial_value) - 1
        annualized_return = (1 + total_return) ** (252 / num_periods) - 1
        return annualized_return
    
    def _calculate_sortino_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sortino ratio."""
        excess_returns = returns - risk_free_rate / 252
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0:
            return np.inf
        
        downside_deviation = np.sqrt(np.mean(downside_returns ** 2))
        return np.sqrt(252) * excess_returns.mean() / downside_deviation
    
    def _calculate_information_ratio(self, returns: pd.Series, benchmark_returns: pd.Series = None) -> float:
        """Calculate information ratio."""
        if benchmark_returns is None:
            # Use zero as benchmark
            excess_returns = returns
        else:
            # Align dates
            common_dates = returns.index.intersection(benchmark_returns.index)
            excess_returns = returns.loc[common_dates] - benchmark_returns.loc[common_dates]
        
        tracking_error = excess_returns.std()
        if tracking_error == 0:
            return 0.0
        
        return np.sqrt(252) * excess_returns.mean() / tracking_error
    
    def compare_strategies(self, 
                          data: pd.DataFrame,
                          strategies: List[Union[Strategy, str]],
                          start_date: Optional[str] = None,
                          end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Compare multiple strategies.
        
        Args:
            data: Price/return data
            strategies: List of strategies to compare
            start_date: Backtest start date
            end_date: Backtest end date
            
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for strategy in strategies:
            try:
                backtest_result = self.run_backtest(data, strategy, start_date, end_date)
                metrics = backtest_result['performance_metrics']
                metrics['strategy'] = backtest_result['strategy']
                results.append(metrics)
            except Exception as e:
                logger.error(f"Error running backtest for {strategy}: {e}")
                continue
        
        return pd.DataFrame(results)
    
    def generate_report(self, results: Dict) -> str:
        """
        Generate a comprehensive backtest report.
        
        Args:
            results: Backtest results dictionary
            
        Returns:
            Formatted report string
        """
        metrics = results['performance_metrics']
        
        report = f"""
        ========================================
        BACKTEST REPORT: {results['strategy']}
        ========================================
        
        PERFORMANCE METRICS:
        - Total Return: {metrics.get('total_return', 0):.2%}
        - Annualized Return: {metrics.get('annualized_return', 0):.2%}
        - Volatility: {metrics.get('volatility', 0):.2%}
        - Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}
        - Sortino Ratio: {metrics.get('sortino_ratio', 0):.2f}
        - Maximum Drawdown: {metrics.get('max_drawdown', 0):.2%}
        - VaR (95%): {metrics.get('var_95', 0):.2%}
        - VaR (99%): {metrics.get('var_99', 0):.2%}
        
        TRADING METRICS:
        - Number of Trades: {metrics.get('num_trades', 0)}
        - Win Rate: {metrics.get('win_rate', 0):.2%}
        - Total Trading Cost: ${metrics.get('total_trading_cost', 0):.2f}
        - Calmar Ratio: {metrics.get('calmar_ratio', 0):.2f}
        
        PORTFOLIO VALUES:
        - Initial Capital: ${self.initial_capital:,.2f}
        - Final Value: ${results['portfolio_values']['Portfolio_Value'].iloc[-1]:,.2f}
        - Net Profit/Loss: ${results['portfolio_values']['Portfolio_Value'].iloc[-1] - self.initial_capital:,.2f}
        """
        
        return report 