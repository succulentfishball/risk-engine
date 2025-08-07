"""
Visualization utilities for the Risk Engine

This module provides Plotly-based visualization functions for
risk analysis, backtesting results, and financial data.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
import logging

logger = logging.getLogger(__name__)


class RiskVisualizer:
    """
    Visualization class for risk analysis and backtesting results.
    
    Provides methods to create interactive charts using Plotly.
    """
    
    def __init__(self):
        """Initialize the visualizer."""
        self.colors = px.colors.qualitative.Set3
    
    def plot_price_data(self, data: pd.DataFrame, symbols: Optional[List[str]] = None) -> go.Figure:
        """
        Plot price data for given symbols.
        
        Args:
            data: DataFrame with price data
            symbols: List of symbols to plot (if None, plot all)
            
        Returns:
            Plotly figure object
        """
        if symbols is None:
            symbols = data['Symbol'].unique()
        
        fig = make_subplots(
            rows=len(symbols), cols=1,
            subplot_titles=symbols,
            vertical_spacing=0.05
        )
        
        for i, symbol in enumerate(symbols):
            symbol_data = data[data['Symbol'] == symbol].sort_values('Date')
            
            fig.add_trace(
                go.Scatter(
                    x=symbol_data['Date'],
                    y=symbol_data['Close'],
                    mode='lines',
                    name=symbol,
                    line=dict(color=self.colors[i % len(self.colors)])
                ),
                row=i+1, col=1
            )
        
        fig.update_layout(
            title="Price Data",
            xaxis_title="Date",
            yaxis_title="Price",
            height=200 * len(symbols),
            showlegend=False
        )
        
        return fig
    
    def plot_returns(self, data: pd.DataFrame, symbols: Optional[List[str]] = None) -> go.Figure:
        """
        Plot returns data for given symbols.
        
        Args:
            data: DataFrame with returns data
            symbols: List of symbols to plot (if None, plot all)
            
        Returns:
            Plotly figure object
        """
        if symbols is None:
            symbols = data['Symbol'].unique()
        
        fig = make_subplots(
            rows=len(symbols), cols=1,
            subplot_titles=[f"{symbol} Returns" for symbol in symbols],
            vertical_spacing=0.05
        )
        
        for i, symbol in enumerate(symbols):
            symbol_data = data[data['Symbol'] == symbol].sort_values('Date')
            
            fig.add_trace(
                go.Scatter(
                    x=symbol_data['Date'],
                    y=symbol_data['Returns'],
                    mode='lines',
                    name=symbol,
                    line=dict(color=self.colors[i % len(self.colors)])
                ),
                row=i+1, col=1
            )
        
        fig.update_layout(
            title="Returns Data",
            xaxis_title="Date",
            yaxis_title="Returns",
            height=200 * len(symbols),
            showlegend=False
        )
        
        return fig
    
    def plot_var_evolution(self, var_data: pd.Series, title: str = "VaR Evolution") -> go.Figure:
        """
        Plot VaR evolution over time.
        
        Args:
            var_data: Series with VaR values over time
            title: Chart title
            
        Returns:
            Plotly figure object
        """
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=var_data.index,
                y=var_data.values,
                mode='lines',
                name='VaR',
                line=dict(color='red', width=2)
            )
        )
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="VaR",
            height=400
        )
        
        return fig
    
    def plot_volatility_evolution(self, vol_data: pd.Series, title: str = "Volatility Evolution") -> go.Figure:
        """
        Plot volatility evolution over time.
        
        Args:
            vol_data: Series with volatility values over time
            title: Chart title
            
        Returns:
            Plotly figure object
        """
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=vol_data.index,
                y=vol_data.values,
                mode='lines',
                name='Volatility',
                line=dict(color='blue', width=2)
            )
        )
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Volatility",
            height=400
        )
        
        return fig
    
    def plot_correlation_heatmap(self, corr_matrix: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
        """
        Plot correlation matrix as a heatmap.
        
        Args:
            corr_matrix: Correlation matrix DataFrame
            title: Chart title
            
        Returns:
            Plotly figure object
        """
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmid=0,
            text=np.round(corr_matrix.values, 3),
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=title,
            height=500,
            width=500
        )
        
        return fig
    
    def plot_pca_results(self, pca_result: Dict, title: str = "PCA Results") -> go.Figure:
        """
        Plot PCA results including explained variance and components.
        
        Args:
            pca_result: Dictionary with PCA results
            title: Chart title
            
        Returns:
            Plotly figure object
        """
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Explained Variance Ratio", "Cumulative Explained Variance"],
            specs=[[{"type": "bar"}, {"type": "scatter"}]]
        )
        
        # Explained variance ratio
        components = [f"PC{i+1}" for i in range(len(pca_result['explained_variance_ratio']))]
        
        fig.add_trace(
            go.Bar(
                x=components,
                y=pca_result['explained_variance_ratio'],
                name="Explained Variance",
                marker_color=self.colors[0]
            ),
            row=1, col=1
        )
        
        # Cumulative explained variance
        fig.add_trace(
            go.Scatter(
                x=components,
                y=pca_result['cumulative_variance_ratio'],
                mode='lines+markers',
                name="Cumulative Variance",
                line=dict(color=self.colors[1], width=3)
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title=title,
            height=400,
            showlegend=False
        )
        
        return fig
    
    def plot_backtest_results(self, backtest_result: Dict) -> go.Figure:
        """
        Plot comprehensive backtest results.
        
        Args:
            backtest_result: Dictionary with backtest results
            
        Returns:
            Plotly figure object
        """
        portfolio_values = backtest_result['portfolio_values']
        trades = backtest_result['trades']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                "Portfolio Value",
                "Portfolio Returns",
                "Drawdown",
                "Trade Analysis"
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Portfolio value
        fig.add_trace(
            go.Scatter(
                x=portfolio_values['Date'],
                y=portfolio_values['Portfolio_Value'],
                mode='lines',
                name='Portfolio Value',
                line=dict(color='green', width=2)
            ),
            row=1, col=1
        )
        
        # Portfolio returns
        portfolio_values['Returns'] = portfolio_values['Portfolio_Value'].pct_change()
        fig.add_trace(
            go.Scatter(
                x=portfolio_values['Date'],
                y=portfolio_values['Returns'],
                mode='lines',
                name='Returns',
                line=dict(color='blue', width=1)
            ),
            row=1, col=2
        )
        
        # Drawdown
        cumulative_returns = (1 + portfolio_values['Returns']).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        
        fig.add_trace(
            go.Scatter(
                x=portfolio_values['Date'],
                y=drawdown,
                mode='lines',
                name='Drawdown',
                line=dict(color='red', width=2),
                fill='tonexty'
            ),
            row=2, col=1
        )
        
        # Trade analysis (if trades exist)
        if not trades.empty:
            fig.add_trace(
                go.Scatter(
                    x=trades['Date'],
                    y=trades['Value'],
                    mode='markers',
                    name='Trades',
                    marker=dict(
                        color=trades['Value'].apply(lambda x: 'green' if x > 0 else 'red'),
                        size=8
                    )
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title=f"Backtest Results: {backtest_result['strategy']}",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def plot_strategy_comparison(self, comparison_df: pd.DataFrame) -> go.Figure:
        """
        Plot strategy comparison results.
        
        Args:
            comparison_df: DataFrame with strategy comparison results
            
        Returns:
            Plotly figure object
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                "Total Returns",
                "Sharpe Ratios",
                "Maximum Drawdowns",
                "Risk-Return Scatter"
            ]
        )
        
        # Total returns
        fig.add_trace(
            go.Bar(
                x=comparison_df['strategy'],
                y=comparison_df['total_return'],
                name="Total Return",
                marker_color=self.colors[0]
            ),
            row=1, col=1
        )
        
        # Sharpe ratios
        fig.add_trace(
            go.Bar(
                x=comparison_df['strategy'],
                y=comparison_df['sharpe_ratio'],
                name="Sharpe Ratio",
                marker_color=self.colors[1]
            ),
            row=1, col=2
        )
        
        # Maximum drawdowns
        fig.add_trace(
            go.Bar(
                x=comparison_df['strategy'],
                y=comparison_df['max_drawdown'],
                name="Max Drawdown",
                marker_color=self.colors[2]
            ),
            row=2, col=1
        )
        
        # Risk-return scatter
        fig.add_trace(
            go.Scatter(
                x=comparison_df['volatility'],
                y=comparison_df['total_return'],
                mode='markers+text',
                text=comparison_df['strategy'],
                textposition="top center",
                name="Risk-Return",
                marker=dict(
                    size=15,
                    color=self.colors[3],
                    symbol='circle'
                )
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Strategy Comparison",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def plot_rolling_metrics(self, data: pd.DataFrame, window: int = 252) -> go.Figure:
        """
        Plot rolling risk and return metrics.
        
        Args:
            data: DataFrame with returns data
            window: Rolling window size
            
        Returns:
            Plotly figure object
        """
        # Calculate rolling metrics
        returns_matrix = data.pivot(index='Date', columns='Symbol', values='Returns')
        
        rolling_mean = returns_matrix.rolling(window=window).mean() * 252
        rolling_std = returns_matrix.rolling(window=window).std() * np.sqrt(252)
        rolling_sharpe = rolling_mean / rolling_std
        
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=["Rolling Annualized Return", "Rolling Volatility", "Rolling Sharpe Ratio"],
            vertical_spacing=0.05
        )
        
        # Rolling returns
        for i, symbol in enumerate(returns_matrix.columns):
            fig.add_trace(
                go.Scatter(
                    x=rolling_mean.index,
                    y=rolling_mean[symbol],
                    mode='lines',
                    name=f"{symbol} Return",
                    line=dict(color=self.colors[i % len(self.colors)])
                ),
                row=1, col=1
            )
        
        # Rolling volatility
        for i, symbol in enumerate(returns_matrix.columns):
            fig.add_trace(
                go.Scatter(
                    x=rolling_std.index,
                    y=rolling_std[symbol],
                    mode='lines',
                    name=f"{symbol} Vol",
                    line=dict(color=self.colors[i % len(self.colors)]),
                    showlegend=False
                ),
                row=2, col=1
            )
        
        # Rolling Sharpe ratio
        for i, symbol in enumerate(returns_matrix.columns):
            fig.add_trace(
                go.Scatter(
                    x=rolling_sharpe.index,
                    y=rolling_sharpe[symbol],
                    mode='lines',
                    name=f"{symbol} Sharpe",
                    line=dict(color=self.colors[i % len(self.colors)]),
                    showlegend=False
                ),
                row=3, col=1
            )
        
        fig.update_layout(
            title=f"Rolling Metrics ({window}-day window)",
            height=600
        )
        
        return fig
    
    def save_figure(self, fig: go.Figure, filename: str, format: str = 'html'):
        """
        Save a Plotly figure to file.
        
        Args:
            fig: Plotly figure object
            filename: Output filename
            format: Output format ('html', 'png', 'pdf')
        """
        try:
            if format == 'html':
                fig.write_html(filename)
            elif format == 'png':
                fig.write_image(filename)
            elif format == 'pdf':
                fig.write_image(filename)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            logger.info(f"Figure saved to {filename}")
        except Exception as e:
            logger.error(f"Error saving figure: {e}")
            raise 