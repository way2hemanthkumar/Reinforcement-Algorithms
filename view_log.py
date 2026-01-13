"""
View Detailed Weekly Log - Examine Internal Bandit Variables
"""

import pandas as pd


def view_detailed_log(filepath: str = "data/detailed_weekly_log.csv"):
    """
    Load and display detailed weekly log with all internal variables
    
    Args:
        filepath: Path to the detailed log CSV file
    """
    print("=" * 100)
    print("DETAILED WEEKLY LOG - INTERNAL BANDIT VARIABLES")
    print("=" * 100)
    
    # Load data
    df = pd.read_csv(filepath)
    
    # Set display options
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 30)
    
    print(f"\nTotal Weeks: {len(df)}")
    print(f"Date Range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}")
    
    # Show column information
    print("\n" + "-" * 100)
    print("AVAILABLE COLUMNS:")
    print("-" * 100)
    print("""
    Basic Info:
      - week: Week number in backtest
      - date: Date of the week
      - selected_arm: Which arm (0=Momentum, 1=MeanReversion, 2=LowVol)
      - selected_strategy: Strategy name
      - selection_type: 'explore' or 'exploit'
      - epsilon: Exploration rate used
      
    Reward & Q-Values:
      - reward: Return received this week
      - q_momentum_before: Momentum Q-value BEFORE update
      - q_mean_reversion_before: Mean Reversion Q-value BEFORE update
      - q_low_volatility_before: Low Volatility Q-value BEFORE update
      - q_momentum_after: Momentum Q-value AFTER update
      - q_mean_reversion_after: Mean Reversion Q-value AFTER update
      - q_low_volatility_after: Low Volatility Q-value AFTER update
      
    Usage Counts:
      - momentum_count: Times Momentum was selected
      - mean_reversion_count: Times Mean Reversion was selected
      - low_volatility_count: Times Low Volatility was selected
      - num_stocks_selected: Number of stocks in portfolio
    """)
    
    # Key metrics columns
    key_cols = ['week', 'selected_strategy', 'selection_type', 'epsilon', 'reward',
                'q_momentum_after', 'q_mean_reversion_after', 'q_low_volatility_after']
    
    # Show first 10 weeks
    print("-" * 100)
    print("\nFIRST 10 WEEKS - KEY METRICS:")
    print("-" * 100)
    print(df[key_cols].head(10).to_string(index=False))
    
    # Show last 10 weeks
    print("\n" + "-" * 100)
    print("LAST 10 WEEKS - KEY METRICS:")
    print("-" * 100)
    print(df[key_cols].tail(10).to_string(index=False))
    
    # Exploration vs Exploitation Analysis
    print("\n" + "=" * 100)
    print("EXPLORATION vs EXPLOITATION ANALYSIS")
    print("=" * 100)
    
    explore_count = (df['selection_type'] == 'explore').sum()
    exploit_count = (df['selection_type'] == 'exploit').sum()
    total = len(df)
    
    print(f"\nExploration: {explore_count} times ({explore_count/total*100:.1f}%)")
    print(f"Exploitation: {exploit_count} times ({exploit_count/total*100:.1f}%)")
    
    # Show which strategies were explored vs exploited
    print("\nStrategy Selection Breakdown:")
    for strategy in df['selected_strategy'].unique():
        strategy_df = df[df['selected_strategy'] == strategy]
        explore = (strategy_df['selection_type'] == 'explore').sum()
        exploit = (strategy_df['selection_type'] == 'exploit').sum()
        print(f"  {strategy:20s}: Explored {explore:2d} times, Exploited {exploit:2d} times")
    
    # Q-value evolution
    print("\n" + "=" * 100)
    print("Q-VALUE EVOLUTION (Every 5 weeks)")
    print("=" * 100)
    
    evolution_cols = ['week', 'q_momentum_after', 'q_mean_reversion_after', 'q_low_volatility_after']
    evolution_df = df[evolution_cols].iloc[::5]  # Every 5th week
    print(evolution_df.to_string(index=False))
    
    # Reward statistics by selection type
    print("\n" + "=" * 100)
    print("REWARD STATISTICS")
    print("=" * 100)
    
    print("\nBy Selection Type:")
    print(df.groupby('selection_type')['reward'].agg(['count', 'mean', 'std', 'min', 'max']))
    
    print("\nBy Strategy:")
    print(df.groupby('selected_strategy')['reward'].agg(['count', 'mean', 'std', 'min', 'max']))
    
    # Learning progression
    print("\n" + "=" * 100)
    print("LEARNING PROGRESSION")
    print("=" * 100)
    
    # Split into quarters
    quarter_size = len(df) // 4
    for i in range(4):
        start_idx = i * quarter_size
        end_idx = start_idx + quarter_size if i < 3 else len(df)
        quarter_df = df.iloc[start_idx:end_idx]
        
        print(f"\nQuarter {i+1} (Weeks {quarter_df['week'].iloc[0]}-{quarter_df['week'].iloc[-1]}):")
        print(f"  Avg Reward: {quarter_df['reward'].mean():.4f}")
        print(f"  Exploration Rate: {(quarter_df['selection_type'] == 'explore').sum() / len(quarter_df) * 100:.1f}%")
        print(f"  Most Selected: {quarter_df['selected_strategy'].mode()[0]}")
        print(f"  Final Q-values: M={quarter_df['q_momentum_after'].iloc[-1]:.4f}, "
              f"MR={quarter_df['q_mean_reversion_after'].iloc[-1]:.4f}, "
              f"LV={quarter_df['q_low_volatility_after'].iloc[-1]:.4f}")
    
    print("\n" + "=" * 100)
    
    return df


def compare_q_values(filepath: str = "data/detailed_weekly_log.csv"):
    """Show how Q-values changed over time"""
    df = pd.read_csv(filepath)
    
    print("\n" + "=" * 100)
    print("Q-VALUE CHANGES WEEK-BY-WEEK")
    print("=" * 100)
    
    for idx, row in df.iterrows():
        week = row['week']
        strategy = row['selected_strategy']
        selection = row['selection_type']
        reward = row['reward']
        
        print(f"\nWeek {week}: {strategy} ({selection})")
        print(f"  Reward: {reward:+.4f}")
        print(f"  Q-values BEFORE: M={row['q_momentum_before']:.4f}, "
              f"MR={row['q_mean_reversion_before']:.4f}, "
              f"LV={row['q_low_volatility_before']:.4f}")
        print(f"  Q-values AFTER:  M={row['q_momentum_after']:.4f}, "
              f"MR={row['q_mean_reversion_after']:.4f}, "
              f"LV={row['q_low_volatility_after']:.4f}")
        
        # Calculate changes
        if row['selected_arm'] == 0:
            change = row['q_momentum_after'] - row['q_momentum_before']
            print(f"  → Momentum Q changed by {change:+.6f}")
        elif row['selected_arm'] == 1:
            change = row['q_mean_reversion_after'] - row['q_mean_reversion_before']
            print(f"  → Mean Reversion Q changed by {change:+.6f}")
        else:
            change = row['q_low_volatility_after'] - row['q_low_volatility_before']
            print(f"  → Low Volatility Q changed by {change:+.6f}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        # Show detailed week-by-week Q-value changes
        compare_q_values()
    else:
        # Show summary view
        df = view_detailed_log()
        
        print("\n💡 TIP: Run with --compare flag to see week-by-week Q-value changes")
        print("   python view_log.py --compare")
