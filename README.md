# Nifty 50 Multi-Armed Bandit Trading Strategy

A reinforcement learning approach to trading strategy selection using multi-armed bandit algorithms on Nifty 50 stocks.

## Overview

This project implements a **k-armed bandit reinforcement learning** system that dynamically selects among three distinct trading strategies each week based on their performance. The system trades individual stocks from the Nifty 50 index.

## Three Trading Strategies

### 1. **Momentum Strategy** 🚀
- **Logic**: Selects stocks with highest recent price momentum (4-week returns)
- **Best Performance**: Bull markets and uptrends
- **Selection Criteria**: Top 10 stocks with highest momentum above their moving averages

### 2. **Mean Reversion Strategy** 📉➡️📈
- **Logic**: Identifies oversold stocks expected to bounce back
- **Best Performance**: After market corrections and down weeks
- **Selection Criteria**: Top 10 most oversold stocks (price < moving average, low RSI)

### 3. **Low Volatility Strategy** 🛡️
- **Logic**: Selects most stable, defensive stocks
- **Best Performance**: Sideways/uncertain markets
- **Selection Criteria**: Top 10 stocks with lowest volatility (80% equity allocation)

## Multi-Armed Bandit Framework

- **3 Arms**: Each trading strategy is an "arm"
- **Weekly Decisions**: Every week, the bandit algorithm selects which strategy to use
- **Learning**: The algorithm learns which strategy performs best over time
- **Algorithm**: Epsilon-greedy (ε = 0.1) with exploration-exploitation tradeoff

## Project Structure

```
Reinforcement Algorithms/
├── utils/
│   ├── __init__.py
│   └── data_loader.py          # Nifty 50 data fetching with yfinance
├── strategies/
│   ├── __init__.py
│   ├── base_strategy.py        # Abstract base class
│   ├── momentum_strategy.py    # Momentum implementation
│   ├── mean_reversion_strategy.py  # Mean reversion implementation
│   └── low_volatility_strategy.py  # Low volatility implementation
├── bandits/
│   ├── __init__.py
│   └── epsilon_greedy.py       # Epsilon-greedy algorithm
├── main.py                     # Main backtest framework
├── visualize_results.py        # Visualization tools
└── requirements.txt            # Dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Backtest

```python
python main.py
```

This will:
1. Fetch 52 weeks of Nifty 50 stock data
2. Run backtest with weekly strategy selection
3. Display performance summary

### Visualize Results

```python
from main import main
from visualize_results import BacktestVisualizer

# Run backtest
backtest, results_df = main()

# Create visualizations
visualizer = BacktestVisualizer(
    backtest.backtest_results,
    backtest.strategy_performance
)

visualizer.create_all_plots()
```

## Key Features

- **Real Market Data**: Uses yfinance to fetch actual Nifty 50 stock prices
- **Weekly Rebalancing**: Strategies select new portfolios each week
- **Performance Tracking**: Comprehensive metrics for both bandit and individual strategies
- **Visualization**: Multiple charts showing performance, strategy selection, and Q-value evolution
- **Modular Design**: Easy to add new strategies or bandit algorithms

## Performance Metrics

The system tracks:
- Cumulative returns
- Sharpe ratio
- Win rate
- Maximum drawdown
- Strategy selection frequency
- Q-values (learned strategy values)

## Technical Indicators Used

- **Momentum**: 4-week and 12-week price momentum
- **Moving Averages**: 4-week and 12-week SMAs
- **Volatility**: Rolling standard deviation of returns
- **RSI**: 14-period Relative Strength Index
- **Price-to-MA Ratio**: For identifying oversold conditions

## Future Enhancements

- [ ] Additional bandit algorithms (UCB, Thompson Sampling, Gradient Bandit)
- [ ] More sophisticated strategies
- [ ] Transaction cost modeling
- [ ] Real-time trading integration
- [ ] Hyperparameter optimization

## Data Source

- **Index**: Nifty 50 (NSE India)
- **Provider**: Yahoo Finance via yfinance
- **Timeframe**: Last 52 weeks
- **Frequency**: Weekly data (Friday close)

## Author

Built for demonstrating reinforcement learning applications in algorithmic trading.

## License

MIT License
