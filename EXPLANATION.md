# Nifty 50 Multi-Armed Bandit Trading System - Detailed Explanation

## Table of Contents
1. [Project Overview](#project-overview)
2. [Data Collection](#data-collection)
3. [Trading Strategies](#trading-strategies)
4. [Multi-Armed Bandit Algorithm](#multi-armed-bandit-algorithm)
5. [Backtesting Framework](#backtesting-framework)
6. [How Everything Works Together](#how-everything-works-together)

---

## 1. Project Overview

### What Problem Are We Solving?

In trading, there are many different strategies:
- **Momentum trading**: Buy winners that keep going up
- **Mean reversion**: Buy losers that will bounce back
- **Low volatility**: Buy stable stocks for safety

**The Question**: Which strategy should you use THIS week?

**The Solution**: Use Reinforcement Learning (Multi-Armed Bandit) to automatically learn which strategy works best and switch between them intelligently.

### The Analogy: Slot Machines (Bandits)

Imagine 3 slot machines (bandits):
- Machine 1 = Momentum Strategy
- Machine 2 = Mean Reversion Strategy  
- Machine 3 = Low Volatility Strategy

Each week you must choose ONE machine to play. The **Multi-Armed Bandit algorithm** learns which machine pays out best and helps you choose wisely while still exploring new options.

---

## 2. Data Collection

### File: `utils/data_loader.py`

#### What It Does:
Downloads historical stock prices for all 50 stocks in the Nifty 50 index and prepares them for analysis.

#### Key Components:

**A. Stock Tickers List**
```python
NIFTY50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", ...
]
```
- These are the 50 largest Indian companies
- `.NS` suffix means they trade on the NSE (National Stock Exchange)
- We fixed `TATAMOTORS.NS` to `TATAMTRDVR.NS` (DVR = Differential Voting Rights share)

**B. CSV Storage System**

Instead of downloading every time, we save data to CSV files:

1. **First Run** (use_saved=False):
   ```
   Download from Yahoo Finance → Save to CSV
   data/nifty50_daily.csv    (daily prices)
   data/nifty50_weekly.csv   (weekly prices)
   ```

2. **Subsequent Runs** (use_saved=True):
   ```
   Load from CSV (instant, no download needed!)
   ```

**C. Data Processing Steps**

```python
fetch_data() → download from yfinance
    ↓
convert_to_weekly() → aggregate daily to weekly (Friday close)
    ↓
calculate_features() → compute indicators (momentum, volatility, RSI)
```

#### Technical Indicators Calculated:

1. **Momentum (4-week, 12-week)**
   - How much stock price changed over 4 or 12 weeks
   - Example: If price was ₹100, now ₹110 → +10% momentum

2. **Moving Averages (SMA)**
   - Average price over last 4 or 12 weeks
   - Smooths out noise to see trend

3. **Price-to-MA Ratio**
   - Current price ÷ Moving average
   - > 1.0 = Stock above average (bullish)
   - < 1.0 = Stock below average (bearish/oversold)

4. **Volatility**
   - Standard deviation of returns
   - High = risky, jumpy stock
   - Low = stable, defensive stock

5. **RSI (Relative Strength Index)**
   - Measures if stock is overbought (>70) or oversold (<30)
   - Scale: 0-100

---

## 3. Trading Strategies

### File: `strategies/base_strategy.py`

All strategies inherit from `BaseStrategy` which provides:
- Portfolio tracking
- Performance calculation
- Return measurement

### Strategy 1: Momentum Strategy
**File**: `strategies/momentum_strategy.py`

#### Logic:
"Buy stocks that are going UP the fastest"

```python
def select_stocks():
    1. Calculate 4-week momentum for all 50 stocks
    2. Filter: Keep only stocks above their moving average
    3. Sort by momentum (highest first)
    4. Select top 10 stocks
```

#### When It Works Best:
- **Bull markets**: When market is trending upward
- **Strong trends**: Clear directional movement
- **High momentum**: Many stocks showing positive momentum

#### Example:
```
Week 1: Nifty 50 stocks
  RELIANCE: +8% (4-week)
  TCS: +12% (4-week)  ← SELECT
  INFY: +10% (4-week) ← SELECT
  SBIN: -2% (4-week)  ← REJECT
  ...
Select top 10 with highest momentum
```

---

### Strategy 2: Mean Reversion Strategy
**File**: `strategies/mean_reversion_strategy.py`

#### Logic:
"Buy stocks that fell too much and will bounce back"

```python
def select_stocks():
    1. Calculate price-to-moving-average ratio for all stocks
    2. Filter: Keep only oversold stocks (price < 95% of MA)
    3. Check RSI: Prefer stocks with RSI < 40 (oversold)
    4. Sort by most oversold
    5. Select top 10 stocks
```

#### When It Works Best:
- **After corrections**: When market dips/falls
- **Down weeks**: Stocks temporarily beaten down
- **Market panic**: Fear-driven selloffs

#### Example:
```
Week 1: After market correction
  HDFC Bank: Price/MA = 0.92 (8% below average) ← SELECT
  ICICI Bank: Price/MA = 0.88 (12% below)      ← SELECT
  Reliance: Price/MA = 1.05 (above average)    ← REJECT
  ...
Select 10 most oversold stocks
```

---

### Strategy 3: Low Volatility Strategy
**File**: `strategies/low_volatility_strategy.py`

#### Logic:
"Buy the most stable, defensive stocks"

```python
def select_stocks():
    1. Calculate 12-week volatility for all stocks
    2. Sort by volatility (lowest first)
    3. Select top 10 least volatile stocks
    4. Use 80% equity, 20% cash allocation (defensive)
```

#### When It Works Best:
- **Sideways markets**: No clear trend
- **High uncertainty**: Market choppy/volatile
- **Risk-off sentiment**: Investors want safety

#### Example:
```
Week 1: Volatile market
  ITC: Volatility = 1.2% (very stable)      ← SELECT
  HUL: Volatility = 1.5% (stable)           ← SELECT
  Adani: Volatility = 8.5% (very volatile)  ← REJECT
  ...
Select 10 least volatile stocks
```

---

## 4. Multi-Armed Bandit Algorithm

### File: `bandits/epsilon_greedy.py`

#### The Core Problem:
**Exploration vs Exploitation Tradeoff**

- **Exploit**: Use the strategy that has worked best so far (safe)
- **Explore**: Try other strategies to learn if they're better (risky)

#### Epsilon-Greedy Algorithm

```python
epsilon = 0.1  # 10% exploration

def select_arm():
    random_number = random()
    
    if random_number < 0.1:  # 10% of time
        # EXPLORE: Pick random strategy
        return random_choice([0, 1, 2])
    else:  # 90% of time
        # EXPLOIT: Pick best strategy
        return strategy_with_highest_Q_value
```

#### Q-Values (Strategy Value Estimates)

The algorithm maintains Q-values for each strategy:
```
Q[Momentum] = average return when using Momentum
Q[Mean Reversion] = average return when using Mean Reversion
Q[Low Volatility] = average return when using Low Volatility
```

**Update Rule** (after each week):
```python
# Incremental average formula
Q_new = Q_old + (1/N) * (actual_return - Q_old)

Where:
- N = number of times we've tried this strategy
- actual_return = what we earned this week
- Q_old = previous estimate
```

#### Example Walkthrough:

```
Week 1: Initial state
  Q = [0, 0, 0]  (no knowledge)
  Select: Random (exploration)
  Choose: Momentum
  Return: +2%
  Update: Q[Momentum] = 0 + 1*(0.02 - 0) = 0.02

Week 2: 
  Q = [0.02, 0, 0]
  Roll dice: 0.95 > 0.1 → Exploit
  Choose: Momentum (highest Q)
  Return: +1.5%
  Update: Q[Momentum] = 0.02 + 0.5*(0.015 - 0.02) = 0.0175

Week 3:
  Q = [0.0175, 0, 0]
  Roll dice: 0.05 < 0.1 → Explore!
  Choose: Mean Reversion (random)
  Return: -0.5%
  Update: Q[Mean Reversion] = 0 + 1*(-0.005) = -0.005

Week 4:
  Q = [0.0175, -0.005, 0]
  Roll dice: 0.85 > 0.1 → Exploit
  Choose: Momentum (best Q)
  ...continues learning...
```

---

## 5. Backtesting Framework

### File: `main.py`

The `StrategyBacktest` class orchestrates everything:

#### Weekly Decision Loop:

```python
for each_week in last_52_weeks:
    
    # 1. GET CURRENT MARKET DATA
    features = get_week_features(week)
    # Returns: momentum, volatility, RSI for all 50 stocks
    
    # 2. BANDIT SELECTS STRATEGY
    selected_arm = bandit.select_arm()
    # Returns: 0 (Momentum), 1 (Mean Rev), or 2 (Low Vol)
    
    # 3. SELECTED STRATEGY PICKS STOCKS
    selected_strategy = strategies[selected_arm]
    stocks = selected_strategy.select_stocks(features)
    # Returns: List of 10 stock tickers
    
    # 4. CALCULATE NEXT WEEK'S RETURN
    next_week_returns = get_next_week_returns(week)
    portfolio_return = average(returns of selected stocks)
    
    # 5. UPDATE BANDIT WITH REWARD
    bandit.update(selected_arm, portfolio_return)
    # Bandit learns from this week's performance
    
    # 6. RECORD RESULTS
    save_results(week, strategy, return, stocks)
```

#### What Gets Tracked:

**For the Bandit:**
- Cumulative return
- Sharpe ratio (return / risk)
- Win rate (% weeks positive)
- Max drawdown (worst loss)
- Strategy selection frequency

**For Each Individual Strategy:**
- Same metrics but running independently
- This shows what would happen with "buy-and-hold" each strategy

---

## 6. How Everything Works Together

### Complete Flow Diagram:

```
START
  ↓
[Load/Download Data] (data_loader.py)
  ↓
[Convert to Weekly] (aggregate daily → weekly)
  ↓
[Calculate Features] (momentum, volatility, RSI)
  ↓
WEEK 1: ───────────────────────────────────
  ↓
[Bandit Algorithm] (epsilon_greedy.py)
  ↓ (selects strategy)
  ├→ Momentum Strategy?
  ├→ Mean Reversion Strategy?
  └→ Low Volatility Strategy?
  ↓ (chosen strategy)
[Strategy Logic] (select 10 stocks)
  ↓
[Wait for Next Week]
  ↓
[Calculate Return] (average of 10 stocks)
  ↓
[Update Bandit Q-values] (learning)
  ↓
WEEK 2: (repeat) ──────────────────────────
  ↓
  ... continues for all weeks ...
  ↓
[Generate Results] (summary + visualizations)
  ↓
END
```

### Example Run (First 5 Weeks):

```
WEEK 1:
  Market: Up trend starting
  Bandit: Q=[0,0,0], Explores → picks Momentum
  Momentum selects: TCS, INFY, RELIANCE (high momentum stocks)
  Next week return: +2.3%
  Update: Q=[0.023, 0, 0]

WEEK 2:
  Market: Continuing up
  Bandit: Q=[0.023,0,0], Exploits → picks Momentum
  Momentum selects: TCS, HDFCBANK, INFY
  Next week return: +1.8%
  Update: Q=[0.0205, 0, 0]

WEEK 3:
  Market: Small pullback
  Bandit: Explores → picks Mean Reversion
  Mean Rev selects: SBIN, TATASTEEL (oversold stocks)
  Next week return: -0.5%
  Update: Q=[0.0205, -0.005, 0]

WEEK 4:
  Market: Recovery
  Bandit: Exploits → picks Momentum (best Q)
  Momentum selects: BAJFINANCE, TCS, TITAN
  Next week return: +2.1%
  Update: Q=[0.0213, -0.005, 0]

WEEK 5:
  Market: Sideways
  Bandit: Explores → picks Low Volatility
  Low Vol selects: ITC, HUL, NESTLEIND (stable stocks)
  Next week return: +0.8%
  Update: Q=[0.0213, -0.005, 0.008]
```

After 35 weeks, the bandit learns:
- Momentum works best (selected 85% of time)
- Mean Reversion doesn't work well (selected 5%)
- Low Volatility is okay (selected 9%)

---

## Key Concepts Summary

### 1. **Why 3 Strategies?**
Different market conditions favor different approaches:
- Up markets → Momentum wins
- Down markets → Mean Reversion wins
- Sideways → Low Volatility wins

### 2. **Why Reinforcement Learning?**
Instead of picking one strategy forever, the bandit:
- Learns which works best
- Adapts to changing markets
- Balances trying new things vs sticking with what works

### 3. **Why Weekly Decisions?**
- Long enough for strategies to show results
- Short enough to adapt to market changes
- Practical for real trading (not too frequent)

### 4. **The Epsilon Parameter**
```
ε = 0.1 → 10% exploration, 90% exploitation (balanced)
ε = 0.0 → 0% exploration, 100% exploitation (pure greedy)
ε = 0.3 → 30% exploration, 70% exploitation (more exploring)
```

### 5. **CSV Storage Benefits**
- Download once, use many times
- Much faster (no API calls)
- Easy to inspect data
- Works offline

---

## Running the Code

### First Time (Download Data):
```python
python example.py  # with use_saved_data=False in code
```
Downloads all data from Yahoo Finance and saves to CSV.

### Subsequent Times (Use Saved Data):
```python
python example.py  # with use_saved_data=True (default)
```
Loads instantly from CSV, runs backtest in seconds.

### Force Fresh Download:
Change in `example.py`:
```python
backtest.prepare_data(use_saved=False)
```

---

## Output Interpretation

### Multi-Armed Bandit Performance:
```
Cumulative Return: 7.92%     ← Total profit over 35 weeks
Sharpe Ratio: 1.02           ← Risk-adjusted return (>1 is good)
Win Rate: 54.29%             ← Profitable weeks percentage
```

### Q-Values:
```
Momentum: 0.34%       ← Best average weekly return
Mean Reversion: -0.98% ← Worst (lost money)
Low Volatility: -0.07% ← Slightly negative
```

### Strategy Selection:
```
Momentum: 85.7%       ← Bandit learned this works best
Mean Reversion: 5.7%  ← Rarely used (poor performance)
Low Volatility: 8.6%  ← Sometimes useful
```

---

## Next Steps / Extensions

1. **More Bandit Algorithms**: UCB, Thompson Sampling
2. **Better Strategies**: Use ML for stock selection
3. **Transaction Costs**: Add realistic trading fees
4. **Risk Management**: Add stop-losses, position sizing
5. **Live Trading**: Connect to broker API

---

**Questions? Look at the specific file mentioned in each section!**
