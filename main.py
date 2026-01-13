"""
Main Backtesting Framework
Runs multi-armed bandit strategy selection with weekly decisions
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple

from utils.data_loader import Nifty50DataLoader
from strategies import MomentumStrategy, MeanReversionStrategy, LowVolatilityStrategy
from bandits import EpsilonGreedy


class StrategyBacktest:
    """
    Backtest framework for multi-armed bandit strategy selection
    """
    
    def __init__(self, epsilon: float = 0.1):
        """
        Initialize backtest
        
        Args:
            epsilon: Exploration rate for epsilon-greedy
        """
        # Initialize strategies (3 arms)
        self.strategies = [
            MomentumStrategy(num_stocks=10),
            MeanReversionStrategy(num_stocks=10),
            LowVolatilityStrategy(num_stocks=10)
        ]
        
        # Initialize bandit
        self.bandit = EpsilonGreedy(n_arms=len(self.strategies), epsilon=epsilon)
        
        # Data loader
        self.data_loader = Nifty50DataLoader(weeks=52)
        
        # Results storage
        self.backtest_results = []
        self.strategy_performance = {i: [] for i in range(len(self.strategies))}
        self.detailed_weekly_log = []  # Detailed internal variables
        
    def prepare_data(self, use_saved: bool = True):
        """
        Fetch and prepare data for backtesting
        
        Args:
            use_saved: Use saved CSV data if available (False to download fresh)
        """
        print("Preparing Nifty 50 data...")
        self.data_loader.fetch_data(use_saved=use_saved)
        if self.data_loader.weekly_data is None:
            self.data_loader.convert_to_weekly()
        print("Data preparation complete!\n")
        
    def get_week_features(self, week_idx: int) -> Dict[str, pd.Series]:
        """
        Get features for a specific week
        
        Args:
            week_idx: Week index
            
        Returns:
            Dictionary mapping ticker to features
        """
        features = {}
        
        for ticker, df in self.data_loader.weekly_data.items():
            if week_idx < len(df):
                # Calculate features for this week
                stock_data = df.iloc[:week_idx+1]
                
                if len(stock_data) < 13:  # Need minimum data
                    continue
                
                latest = pd.Series()
                latest['returns'] = stock_data['Close'].pct_change().iloc[-1]
                latest['momentum_4w'] = stock_data['Close'].pct_change(periods=4).iloc[-1]
                latest['momentum_12w'] = stock_data['Close'].pct_change(periods=12).iloc[-1]
                
                sma_4 = stock_data['Close'].rolling(window=4).mean().iloc[-1]
                sma_12 = stock_data['Close'].rolling(window=12).mean().iloc[-1]
                latest['sma_4'] = sma_4
                latest['sma_12'] = sma_12
                latest['price_to_sma4'] = stock_data['Close'].iloc[-1] / sma_4 if sma_4 > 0 else 1.0
                latest['price_to_sma12'] = stock_data['Close'].iloc[-1] / sma_12 if sma_12 > 0 else 1.0
                
                returns_series = stock_data['Close'].pct_change()
                latest['volatility_4w'] = returns_series.rolling(window=4).std().iloc[-1]
                latest['volatility_12w'] = returns_series.rolling(window=12).std().iloc[-1]
                
                # RSI
                delta = stock_data['Close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean().iloc[-1]
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean().iloc[-1]
                if loss > 0:
                    rs = gain / loss
                    latest['rsi'] = 100 - (100 / (1 + rs))
                else:
                    latest['rsi'] = 100
                
                latest['close'] = stock_data['Close'].iloc[-1]
                
                features[ticker] = latest
        
        return features
    
    def get_next_week_returns(self, week_idx: int) -> Dict[str, pd.Series]:
        """
        Get actual returns for next week
        
        Args:
            week_idx: Current week index
            
        Returns:
            Dictionary with next week returns
        """
        next_week_data = {}
        
        for ticker, df in self.data_loader.weekly_data.items():
            if week_idx + 1 < len(df):
                returns = df['Close'].pct_change().iloc[week_idx + 1]
                next_week_data[ticker] = pd.Series({'returns': returns})
        
        return next_week_data
    
    def run_backtest(self, start_week: int = 20, end_week: int = None):
        """
        Run backtest with weekly strategy selection
        
        Args:
            start_week: Week to start backtesting (need data for indicators)
            end_week: Week to end backtesting (None = use all data)
        """
        # Determine number of weeks
        first_ticker = list(self.data_loader.weekly_data.keys())[0]
        total_weeks = len(self.data_loader.weekly_data[first_ticker])
        
        if end_week is None:
            end_week = total_weeks - 1
        
        print(f"Running backtest from week {start_week} to {end_week}")
        print(f"Total weeks: {end_week - start_week + 1}")
        print(f"Bandit: {self.bandit}")
        print("=" * 70)
        
        for week_idx in range(start_week, end_week):
            # Get current week features
            current_features = self.get_week_features(week_idx)
            
            if not current_features:
                continue
            
            # Get week date
            week_date = self.data_loader.weekly_data[first_ticker].index[week_idx]
            
            # Bandit selects strategy
            selected_arm, selection_type = self.bandit.select_arm()
            selected_strategy = self.strategies[selected_arm]
            
            # Capture Q-values BEFORE update
            q_values_before = self.bandit.Q.copy()
            
            # Strategy selects stocks
            selected_stocks = selected_strategy.select_stocks(current_features)
            
            # Get next week returns
            next_week_returns = self.get_next_week_returns(week_idx)
            
            # Calculate portfolio return
            portfolio_return = selected_strategy.calculate_portfolio_return(
                selected_stocks, next_week_returns
            )
            
            # Update bandit with reward
            self.bandit.update(selected_arm, portfolio_return)
            
            # Capture Q-values AFTER update
            q_values_after = self.bandit.Q.copy()
            
            # Record detailed weekly log
            self.detailed_weekly_log.append({
                'week': week_idx - start_week + 1,
                'date': week_date,
                'selected_arm': selected_arm,
                'selected_strategy': selected_strategy.name,
                'selection_type': selection_type,  # 'explore' or 'exploit'
                'epsilon': self.bandit.epsilon,
                'q_values_before': q_values_before.tolist(),
                'q_values_after': q_values_after.tolist(),
                'reward': portfolio_return,
                'arm_counts': self.bandit.N.copy().tolist(),
                'selected_stocks': selected_stocks.copy(),
                'num_stocks_selected': len(selected_stocks)
            })
            
            # Record results
            self.backtest_results.append({
                'week': week_idx - start_week + 1,
                'date': week_date,
                'selected_strategy': selected_strategy.name,
                'selected_arm': selected_arm,
                'portfolio_return': portfolio_return,
                'selected_stocks': selected_stocks.copy(),
                'q_values': self.bandit.Q.copy()
            })
            
            # Also run all strategies independently for comparison
            for idx, strategy in enumerate(self.strategies):
                stocks = strategy.select_stocks(current_features)
                ret = strategy.calculate_portfolio_return(stocks, next_week_returns)
                self.strategy_performance[idx].append({
                    'week': week_idx - start_week + 1,
                    'date': week_date,
                    'return': ret,
                    'stocks': stocks.copy()
                })
            
            # Print detailed progress for each week
            cumulative_return = sum(r['portfolio_return'] for r in self.backtest_results)
            
            print(f"\nWeek {week_idx - start_week + 1} ({week_date.strftime('%Y-%m-%d')}):")
            print(f"  Selection: {selected_strategy.name:15s} ({selection_type:7s})")
            print(f"  Epsilon:   {self.bandit.epsilon:.2f}")
            print(f"  Reward:    {portfolio_return:+.4%}")
            print(f"  Q-values BEFORE: M={q_values_before[0]:+.4%}, MR={q_values_before[1]:+.4%}, LV={q_values_before[2]:+.4%}")
            print(f"  Q-values AFTER:  M={q_values_after[0]:+.4%}, MR={q_values_after[1]:+.4%}, LV={q_values_after[2]:+.4%}")
            print(f"  Arm Counts: M={int(self.bandit.N[0])}, MR={int(self.bandit.N[1])}, LV={int(self.bandit.N[2])}")
            print(f"  Cumulative Return: {cumulative_return:+.2%}")
            print(f"  Stocks: {', '.join(selected_stocks[:3])}{'...' if len(selected_stocks) > 3 else ''}")
        
        print("\n" + "=" * 70)
        print("Backtest Complete!")
        
        # Save detailed log automatically
        self.save_detailed_log()
        
    def get_results_summary(self) -> Dict:
        """
        Get summary of backtest results
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.backtest_results:
            return {}
        
        # Bandit performance
        returns = [r['portfolio_return'] for r in self.backtest_results]
        cumulative_return = np.cumprod([1 + r for r in returns])[-1] - 1
        
        bandit_stats = {
            'total_weeks': len(returns),
            'cumulative_return': cumulative_return,
            'avg_weekly_return': np.mean(returns),
            'volatility': np.std(returns),
            'sharpe_ratio': np.mean(returns) / (np.std(returns) + 1e-6) * np.sqrt(52),
            'win_rate': sum(1 for r in returns if r > 0) / len(returns),
            'max_drawdown': self._calculate_max_drawdown(returns)
        }
        
        # Individual strategy performance (buy-and-hold)
        strategy_stats = {}
        for idx, strategy in enumerate(self.strategies):
            perf = self.strategy_performance[idx]
            if perf:
                strat_returns = [p['return'] for p in perf]
                cum_ret = np.cumprod([1 + r for r in strat_returns])[-1] - 1
                strategy_stats[strategy.name] = {
                    'cumulative_return': cum_ret,
                    'avg_weekly_return': np.mean(strat_returns),
                    'volatility': np.std(strat_returns),
                    'sharpe_ratio': np.mean(strat_returns) / (np.std(strat_returns) + 1e-6) * np.sqrt(52),
                    'win_rate': sum(1 for r in strat_returns if r > 0) / len(strat_returns)
                }
        
        # Bandit statistics
        bandit_info = self.bandit.get_stats()
        
        return {
            'bandit_performance': bandit_stats,
            'strategy_performance': strategy_stats,
            'bandit_stats': bandit_info
        }
    
    def _calculate_max_drawdown(self, returns: List[float]) -> float:
        """Calculate maximum drawdown"""
        cumulative = np.cumprod([1 + r for r in returns])
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return np.min(drawdown)
    
    def print_summary(self):
        """Print formatted summary of results"""
        summary = self.get_results_summary()
        
        print("\n" + "=" * 70)
        print("BACKTEST RESULTS SUMMARY")
        print("=" * 70)
        
        # Bandit performance
        print("\n📊 MULTI-ARMED BANDIT PERFORMANCE:")
        print("-" * 70)
        bp = summary['bandit_performance']
        print(f"Cumulative Return:     {bp['cumulative_return']:>10.2%}")
        print(f"Avg Weekly Return:     {bp['avg_weekly_return']:>10.4%}")
        print(f"Volatility (weekly):   {bp['volatility']:>10.4%}")
        print(f"Sharpe Ratio (annual): {bp['sharpe_ratio']:>10.2f}")
        print(f"Win Rate:              {bp['win_rate']:>10.2%}")
        print(f"Max Drawdown:          {bp['max_drawdown']:>10.2%}")
        
        # Strategy comparison
        print("\n📈 INDIVIDUAL STRATEGY PERFORMANCE (Buy-and-Hold):")
        print("-" * 70)
        for strategy_name, stats in summary['strategy_performance'].items():
            print(f"\n{strategy_name} Strategy:")
            print(f"  Cumulative Return:   {stats['cumulative_return']:>10.2%}")
            print(f"  Avg Weekly Return:   {stats['avg_weekly_return']:>10.4%}")
            print(f"  Sharpe Ratio:        {stats['sharpe_ratio']:>10.2f}")
            print(f"  Win Rate:            {stats['win_rate']:>10.2%}")
        
        # Bandit statistics
        print("\n🎰 BANDIT ALGORITHM STATISTICS:")
        print("-" * 70)
        bi = summary['bandit_stats']
        print(f"Total Rounds:          {bi['total_rounds']}")
        print(f"Epsilon:               {bi['epsilon']}")
        print(f"\nQ-Values (Strategy Value Estimates):")
        for idx, (strategy, q_val) in enumerate(zip(self.strategies, bi['q_values'])):
            print(f"  {strategy.name:20s}: {q_val:>8.4%}")
        
        print(f"\nStrategy Selection Count:")
        for idx, (strategy, count, pct) in enumerate(zip(self.strategies, 
                                                          bi['arm_counts'], 
                                                          bi['arm_percentages'])):
            print(f"  {strategy.name:20s}: {int(count):>4d} times ({pct:>5.1f}%)")
        
        print("\n" + "=" * 70)
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Convert results to DataFrame for analysis
        
        Returns:
            DataFrame with backtest results
        """
        df = pd.DataFrame(self.backtest_results)
        return df
    
    def get_detailed_log_dataframe(self) -> pd.DataFrame:
        """
        Convert detailed weekly log to DataFrame
        
        Returns:
            DataFrame with detailed internal variables for each week
        """
        if not self.detailed_weekly_log:
            return pd.DataFrame()
        
        # Create base dataframe
        df = pd.DataFrame(self.detailed_weekly_log)
        
        # Expand Q-values into separate columns
        df['q_momentum_before'] = df['q_values_before'].apply(lambda x: x[0])
        df['q_mean_reversion_before'] = df['q_values_before'].apply(lambda x: x[1])
        df['q_low_volatility_before'] = df['q_values_before'].apply(lambda x: x[2])
        
        df['q_momentum_after'] = df['q_values_after'].apply(lambda x: x[0])
        df['q_mean_reversion_after'] = df['q_values_after'].apply(lambda x: x[1])
        df['q_low_volatility_after'] = df['q_values_after'].apply(lambda x: x[2])
        
        # Expand arm counts
        df['momentum_count'] = df['arm_counts'].apply(lambda x: x[0])
        df['mean_reversion_count'] = df['arm_counts'].apply(lambda x: x[1])
        df['low_volatility_count'] = df['arm_counts'].apply(lambda x: x[2])
        
        # Drop the list columns
        df = df.drop(['q_values_before', 'q_values_after', 'arm_counts'], axis=1)
        
        return df
    
    def save_detailed_log(self, filepath: str = "data/detailed_weekly_log.csv"):
        """
        Save detailed weekly log to CSV
        
        Args:
            filepath: Path to save the CSV file
        """
        df = self.get_detailed_log_dataframe()
        if not df.empty:
            df.to_csv(filepath, index=False)
            print(f"\n📄 Detailed weekly log saved to {filepath}")
            return filepath
        return None


def main():
    """Main execution function"""
    print("=" * 70)
    print("NIFTY 50 MULTI-ARMED BANDIT TRADING STRATEGY")
    print("=" * 70)
    print()
    
    # Create backtest instance
    backtest = StrategyBacktest(epsilon=0.1)
    
    # Prepare data
    backtest.prepare_data()
    
    # Run backtest
    backtest.run_backtest(start_week=20)
    
    # Print summary
    backtest.print_summary()
    
    # Get results DataFrame
    results_df = backtest.get_results_dataframe()
    print(f"\n📁 Results stored in DataFrame with {len(results_df)} weeks")
    
    # Save detailed weekly log
    backtest.save_detailed_log()
    
    # Get detailed log
    detailed_df = backtest.get_detailed_log_dataframe()
    print(f"📄 Detailed log with {len(detailed_df)} weeks of internal variables")
    
    return backtest, results_df, detailed_df


if __name__ == "__main__":
    backtest, results = main()
