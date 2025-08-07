# Risk Engine Project

A comprehensive risk management system that demonstrates modern data pipelines, mathematical computations, and backtesting frameworks used in quantitative finance.

## 🎯 Project Overview

This risk engine covers the key components of quantitative risk management:

- **Data Pipelines**: Automated data sourcing, cleaning, and processing
- **Mathematical Models**: Linear regression, PCA, VaR, volatility modeling
- **Backtesting Framework**: Strategy testing and performance analysis
- **Modern Technologies**: FastAPI, pandas, numpy, scikit-learn

## 📁 Project Structure

```
risk-engine/
├── src/
│   ├── data/           # Data sourcing and pipelines
│   ├── models/         # Risk models and computations
│   ├── backtesting/    # Backtesting framework
│   ├── api/           # FastAPI web interface
│   └── utils/         # Utility functions
├── tests/             # Unit tests
├── notebooks/         # Jupyter notebooks for analysis
├── config/           # Configuration files
└── data/             # Data storage
```

## 🚀 Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up Environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Run the Application**:
   ```bash
   python -m src.main
   ```

4. **Access the API**:
   - Open http://localhost:8000/docs for interactive API docs
   - API endpoints for risk calculations and backtesting

## 🔧 Key Features

### Data Pipeline
- Automated data fetching from multiple sources (Yahoo Finance, FRED, etc.)
- Data cleaning and preprocessing
- Real-time and historical data support

### Risk Models
- **Value at Risk (VaR)**: Historical, parametric, and Monte Carlo methods
- **Volatility Models**: GARCH, EWMA, realized volatility
- **Factor Models**: PCA-based risk decomposition
- **Linear Regression**: Multi-factor risk modeling

### Backtesting Framework
- Strategy performance evaluation
- Risk-adjusted returns calculation
- Drawdown analysis
- Statistical significance testing

### Web Interface
- RESTful API for risk calculations
- Interactive dashboards
- Real-time risk monitoring

## 📊 Example Usage

```python
from src.data.data_pipeline import DataPipeline
from src.models.risk_models import RiskModels
from src.backtesting.backtester import Backtester

# Initialize data pipeline
pipeline = DataPipeline()
data = pipeline.fetch_data(['AAPL', 'GOOGL', 'MSFT'])

# Calculate risk metrics
risk_models = RiskModels()
var_95 = risk_models.calculate_var(data, confidence_level=0.95)
volatility = risk_models.calculate_volatility(data)

# Run backtest
backtester = Backtester()
results = backtester.run_backtest(data, strategy='buy_and_hold')
```

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_risk_models.py
```

## 📈 Technologies Used

- **Python 3.9+**: Core programming language
- **Pandas & NumPy**: Data manipulation and numerical computing
- **Scikit-learn**: Machine learning models
- **FastAPI**: Modern web framework
- **Plotly**: Interactive visualizations
- **SQLAlchemy**: Database ORM
- **Pytest**: Testing framework

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📝 License

MIT License - see LICENSE file for details 