# Quick Reference Guide

## Run Commands

```bash
# Main backtest
python example.py

# View detailed log (summary)
python view_log.py

# View week-by-week Q-changes
python view_log.py --compare

# Run standalone
python main.py
```

## Key Files to Check

```
✅ data/detailed_weekly_log.csv    → ALL internal variables
✅ data/backtest_results.csv        → Summary results
✅ data/plots/*.png                 → 5 visualization images
```

## Important Columns in detailed_weekly_log.csv

```
selection_type       → "explore" or "exploit"
epsilon              → 0.1 (exploration rate)
reward               → Weekly return
q_*_before           → Q-values BEFORE update
q_*_after            → Q-values AFTER update
*_count              → Times each strategy used
```

## Quick Analysis

```python
import pandas as pd

# Load log
df = pd.read_csv('data/detailed_weekly_log.csv')

# Exploration rate
df['selection_type'].value_counts(normalize=True)

# Strategy usage
df['selected_strategy'].value_counts()

# Q-value progression
df[['week', 'q_momentum_after', 'q_mean_reversion_after', 'q_low_volatility_after']]

# Best/worst weeks
df.nlargest(5, 'reward')[['week', 'selected_strategy', 'reward']]
df.nsmallest(5, 'reward')[['week', 'selected_strategy', 'reward']]
```

## Modify Parameters

Edit `example.py`:

```python
# Change exploration
StrategyBacktest(epsilon=0.2)  # 20% explore

# Change stocks per portfolio
MomentumStrategy(num_stocks=15)  # 15 stocks

# Change time window
backtest.run_backtest(start_week=10, end_week=50)
```

## File Locations

- Code: All `.py` files in root
- Data: `data/` folder
- Plots: `data/plots/` folder
- Docs: `*.md` files in root

## Documentation

- **README.md**: Quick overview
- **EXPLANATION.md**: Detailed how-it-works
- **SYSTEM_OVERVIEW.md**: Complete guide
- **COMPLETE.md**: Feature checklist
- **This file**: Quick commands

---

**Everything ready for your article! 🚀**
