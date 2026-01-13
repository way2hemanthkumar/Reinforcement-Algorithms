"""
Visualization Module for Backtest Results
Creates charts and plots for analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List


class BacktestVisualizer:
    """Visualize backtest results"""
    
    def __init__(self, backtest_results: List[Dict], strategy_performance: Dict):
        """
        Initialize visualizer
        
        Args:
            backtest_results: List of backtest results by week
            strategy_performance: Dictionary with individual strategy performance
        """
        self.results = backtest_results
        self.strategy_perf = strategy_performance
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (14, 10)
        
    def plot_cumulative_returns(self):
        """Plot cumulative returns comparison"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Bandit cumulative returns
        returns = [r['portfolio_return'] for r in self.results]
        cumulative = np.cumprod([1 + r for r in returns])
        weeks = [r['week'] for r in self.results]
        
        ax.plot(weeks, cumulative, label='Multi-Armed Bandit', linewidth=2.5, color='#2E86AB')
        
        # Individual strategy returns
        colors = ['#A23B72', '#F18F01', '#06A77D']
        strategy_names = ['Momentum', 'MeanReversion', 'LowVolatility']
        
        for idx, (name, color) in enumerate(zip(strategy_names, colors)):
            if idx in self.strategy_perf:
                perf = self.strategy_perf[idx]
                strat_returns = [p['return'] for p in perf]
                strat_cumulative = np.cumprod([1 + r for r in strat_returns])
                ax.plot(weeks, strat_cumulative, label=f'{name} Strategy', 
                       linewidth=2, linestyle='--', color=color, alpha=0.7)
        
        ax.set_xlabel('Week', fontsize=12)
        ax.set_ylabel('Cumulative Return (Factor)', fontsize=12)
        ax.set_title('Cumulative Returns: Bandit vs Individual Strategies', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return fig
    
    def plot_strategy_selection(self):
        """Plot strategy selection over time"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        
        # Strategy selection timeline
        weeks = [r['week'] for r in self.results]
        strategies = [r['selected_arm'] for r in self.results]
        
        colors_map = {0: '#A23B72', 1: '#F18F01', 2: '#06A77D'}
        colors = [colors_map[s] for s in strategies]
        
        ax1.scatter(weeks, strategies, c=colors, s=50, alpha=0.6)
        ax1.set_xlabel('Week', fontsize=12)
        ax1.set_ylabel('Strategy Selected', fontsize=12)
        ax1.set_yticks([0, 1, 2])
        ax1.set_yticklabels(['Momentum', 'Mean Reversion', 'Low Volatility'])
        ax1.set_title('Strategy Selection Over Time', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Strategy selection frequency
        strategy_counts = pd.Series(strategies).value_counts().sort_index()
        strategy_labels = ['Momentum', 'Mean Reversion', 'Low Volatility']
        colors_list = ['#A23B72', '#F18F01', '#06A77D']
        
        ax2.bar(range(len(strategy_counts)), strategy_counts.values, color=colors_list, alpha=0.7)
        ax2.set_xlabel('Strategy', fontsize=12)
        ax2.set_ylabel('Number of Times Selected', fontsize=12)
        ax2.set_xticks(range(len(strategy_labels)))
        ax2.set_xticklabels(strategy_labels)
        ax2.set_title('Strategy Selection Frequency', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add percentage labels
        total = sum(strategy_counts.values)
        for i, v in enumerate(strategy_counts.values):
            ax2.text(i, v + 0.5, f'{v/total*100:.1f}%', ha='center', fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_q_values_evolution(self):
        """Plot evolution of Q-values over time"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        weeks = [r['week'] for r in self.results]
        q_values_history = [r['q_values'] for r in self.results]
        
        q_values_array = np.array(q_values_history)
        
        colors = ['#A23B72', '#F18F01', '#06A77D']
        labels = ['Momentum', 'Mean Reversion', 'Low Volatility']
        
        for i, (color, label) in enumerate(zip(colors, labels)):
            ax.plot(weeks, q_values_array[:, i], label=label, linewidth=2, color=color)
        
        ax.set_xlabel('Week', fontsize=12)
        ax.set_ylabel('Q-Value (Estimated Reward)', fontsize=12)
        ax.set_title('Evolution of Strategy Q-Values', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        plt.tight_layout()
        
        return fig
    
    def plot_weekly_returns_distribution(self):
        """Plot distribution of weekly returns"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Bandit returns
        bandit_returns = [r['portfolio_return'] for r in self.results]
        
        axes[0, 0].hist(bandit_returns, bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
        axes[0, 0].axvline(np.mean(bandit_returns), color='red', linestyle='--', 
                          linewidth=2, label=f'Mean: {np.mean(bandit_returns):.2%}')
        axes[0, 0].set_xlabel('Weekly Return', fontsize=10)
        axes[0, 0].set_ylabel('Frequency', fontsize=10)
        axes[0, 0].set_title('Bandit Weekly Returns Distribution', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Individual strategies
        strategy_names = ['Momentum', 'Mean Reversion', 'Low Volatility']
        colors = ['#A23B72', '#F18F01', '#06A77D']
        
        for idx, (name, color) in enumerate(zip(strategy_names, colors)):
            if idx in self.strategy_perf:
                row = 0 if idx == 0 else (1 if idx == 1 else 1)
                col = 1 if idx == 0 else (0 if idx == 1 else 1)
                
                perf = self.strategy_perf[idx]
                strat_returns = [p['return'] for p in perf]
                
                axes[row, col].hist(strat_returns, bins=30, color=color, alpha=0.7, edgecolor='black')
                axes[row, col].axvline(np.mean(strat_returns), color='red', linestyle='--',
                                      linewidth=2, label=f'Mean: {np.mean(strat_returns):.2%}')
                axes[row, col].set_xlabel('Weekly Return', fontsize=10)
                axes[row, col].set_ylabel('Frequency', fontsize=10)
                axes[row, col].set_title(f'{name} Strategy Returns', fontsize=12, fontweight='bold')
                axes[row, col].legend()
                axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_rolling_performance(self, window: int = 10):
        """Plot rolling performance metrics"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        
        weeks = [r['week'] for r in self.results]
        bandit_returns = [r['portfolio_return'] for r in self.results]
        
        # Rolling average return
        rolling_avg = pd.Series(bandit_returns).rolling(window=window).mean()
        
        ax1.plot(weeks, rolling_avg, linewidth=2, color='#2E86AB', label='Bandit')
        
        colors = ['#A23B72', '#F18F01', '#06A77D']
        strategy_names = ['Momentum', 'Mean Reversion', 'Low Volatility']
        
        for idx, (name, color) in enumerate(zip(strategy_names, colors)):
            if idx in self.strategy_perf:
                perf = self.strategy_perf[idx]
                strat_returns = [p['return'] for p in perf]
                strat_rolling = pd.Series(strat_returns).rolling(window=window).mean()
                ax1.plot(weeks, strat_rolling, linewidth=2, linestyle='--', 
                        color=color, alpha=0.7, label=name)
        
        ax1.set_xlabel('Week', fontsize=12)
        ax1.set_ylabel(f'{window}-Week Rolling Avg Return', fontsize=12)
        ax1.set_title(f'Rolling Average Returns ({window}-Week Window)', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        
        # Rolling volatility
        rolling_vol = pd.Series(bandit_returns).rolling(window=window).std()
        
        ax2.plot(weeks, rolling_vol, linewidth=2, color='#2E86AB', label='Bandit')
        
        for idx, (name, color) in enumerate(zip(strategy_names, colors)):
            if idx in self.strategy_perf:
                perf = self.strategy_perf[idx]
                strat_returns = [p['return'] for p in perf]
                strat_vol = pd.Series(strat_returns).rolling(window=window).std()
                ax2.plot(weeks, strat_vol, linewidth=2, linestyle='--',
                        color=color, alpha=0.7, label=name)
        
        ax2.set_xlabel('Week', fontsize=12)
        ax2.set_ylabel(f'{window}-Week Rolling Volatility', fontsize=12)
        ax2.set_title(f'Rolling Volatility ({window}-Week Window)', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def create_all_plots(self, save_dir: str = "data/plots", show: bool = False):
        """
        Create all visualization plots
        
        Args:
            save_dir: Directory to save plots (default: data/plots)
            show: Whether to display plots (default: False, only save)
        """
        # Create directory if it doesn't exist
        import os
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        print("\nCreating visualizations...")
        
        fig1 = self.plot_cumulative_returns()
        fig2 = self.plot_strategy_selection()
        fig3 = self.plot_q_values_evolution()
        fig4 = self.plot_weekly_returns_distribution()
        fig5 = self.plot_rolling_performance()
        
        # Always save
        files_saved = []
        fig1.savefig(f"{save_dir}/cumulative_returns.png", dpi=300, bbox_inches='tight')
        files_saved.append(f"{save_dir}/cumulative_returns.png")
        
        fig2.savefig(f"{save_dir}/strategy_selection.png", dpi=300, bbox_inches='tight')
        files_saved.append(f"{save_dir}/strategy_selection.png")
        
        fig3.savefig(f"{save_dir}/q_values_evolution.png", dpi=300, bbox_inches='tight')
        files_saved.append(f"{save_dir}/q_values_evolution.png")
        
        fig4.savefig(f"{save_dir}/returns_distribution.png", dpi=300, bbox_inches='tight')
        files_saved.append(f"{save_dir}/returns_distribution.png")
        
        fig5.savefig(f"{save_dir}/rolling_performance.png", dpi=300, bbox_inches='tight')
        files_saved.append(f"{save_dir}/rolling_performance.png")
        
        print(f"✓ All plots saved to {save_dir}/")
        for f in files_saved:
            print(f"  - {f}")
        
        if show:
            plt.show()
        else:
            plt.close('all')  # Close all figures to free memory
        
        print("Visualizations complete!")
        return files_saved


if __name__ == "__main__":
    # This would be run after main.py
    print("Import this module and use after running main.py backtest")
