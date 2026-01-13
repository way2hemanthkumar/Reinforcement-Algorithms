"""
Example: How to Run the Backtest and Generate Visualizations
"""

from main import StrategyBacktest
from visualize_results import BacktestVisualizer


def run_example(use_saved_data: bool = True):
    """
    Example workflow
    
    Args:
        use_saved_data: If True, uses saved CSV data. If False, downloads fresh data from Yahoo Finance
    """
    
    print("=" * 70)
    print("NIFTY 50 MULTI-ARMED BANDIT EXAMPLE")
    print("=" * 70)
    
    # Step 1: Create backtest with epsilon=0.15 (15% exploration)
    print("\n1. Creating backtest with epsilon-greedy (e=0.15)...")
    backtest = StrategyBacktest(epsilon=0.15)
    
    # Step 2: Fetch and prepare data
    if use_saved_data:
        print("\n2. Loading Nifty 50 data from saved CSV files...")
    else:
        print("\n2. Downloading fresh Nifty 50 data from Yahoo Finance...")
    backtest.prepare_data(use_saved=use_saved_data)
    
    # Step 3: Run backtest
    print("\n3. Running backtest with weekly strategy selection...")
    backtest.run_backtest(start_week=20)
    
    # Step 4: Print summary
    print("\n4. Generating summary report...")
    backtest.print_summary()
    
    # Step 5: Create visualizations
    print("\n5. Creating visualizations...")
    visualizer = BacktestVisualizer(
        backtest.backtest_results,
        backtest.strategy_performance
    )
    
    # Generate and save all plots (don't display)
    saved_plots = visualizer.create_all_plots(save_dir="data/plots", show=False)
    
    # Step 6: Get results DataFrames for further analysis
    print("\n6. Exporting results...")
    results_df = backtest.get_results_dataframe()
    detailed_df = backtest.get_detailed_log_dataframe()
    
    # Save main results
    results_df.to_csv('data/backtest_results.csv', index=False)
    print(f"✓ Saved backtest results to data/backtest_results.csv")
    
    # Save detailed log (already saved by backtest)
    print(f"✓ Detailed weekly log saved (see above)")
    
    print(f"\n📊 Summary:")
    print(f"  - {len(results_df)} weeks of backtest results")
    print(f"  - {len(detailed_df)} weeks of detailed internal variables")
    print(f"  - {len(saved_plots)} visualization plots saved")
    
    print("\n📋 First 10 weeks - Basic Results:")
    print(results_df[['week', 'date', 'selected_strategy', 'portfolio_return']].head(10).to_string(index=False))
    
    print("\n🔍 First 10 weeks - Detailed Internals:")
    detail_cols = ['week', 'selected_strategy', 'selection_type', 'epsilon', 'reward', 
                   'q_momentum_after', 'q_mean_reversion_after', 'q_low_volatility_after']
    print(detailed_df[detail_cols].head(10).to_string(index=False))
    
    return backtest, results_df, detailed_df, visualizer


def run_comparison():
    """Compare different epsilon values"""
    
    print("\n" + "=" * 70)
    print("COMPARING DIFFERENT EPSILON VALUES")
    print("=" * 70)
    
    epsilons = [0.0, 0.1, 0.2, 0.3]
    results = {}
    
    for eps in epsilons:
        print(f"\n\nRunning with e = {eps}...")
        print("-" * 70)
        
        backtest = StrategyBacktest(epsilon=eps)
        backtest.prepare_data()
        backtest.run_backtest(start_week=20)
        
        summary = backtest.get_results_summary()
        results[eps] = summary['bandit_performance']
    
    # Print comparison
    print("\n\n" + "=" * 70)
    print("EPSILON COMPARISON RESULTS")
    print("=" * 70)
    print(f"{'Epsilon':<10} {'Cum Return':<15} {'Sharpe':<12} {'Win Rate':<12}")
    print("-" * 70)
    
    for eps, perf in results.items():
        print(f"{eps:<10.2f} {perf['cumulative_return']:<15.2%} "
              f"{perf['sharpe_ratio']:<12.2f} {perf['win_rate']:<12.2%}")
    
    return results


if __name__ == "__main__":
    # Run basic example
    # Set use_saved_data=False to download fresh data from Yahoo Finance
    # Set use_saved_data=True to use previously saved CSV data (faster)
    backtest, results_df, detailed_df, visualizer = run_example(use_saved_data=True)
    
    # Uncomment to run epsilon comparison
    # comparison_results = run_comparison()
