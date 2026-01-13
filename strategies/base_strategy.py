"""
Base Strategy Class
All trading strategies inherit from this class
"""

from abc import ABC, abstractmethod
import pandas as pd
from typing import List, Dict


class BaseStrategy(ABC):
    """Abstract base class for trading strategies"""
    
    def __init__(self, name: str, num_stocks: int = 10):
        """
        Initialize strategy
        
        Args:
            name: Strategy name
            num_stocks: Number of stocks to hold in portfolio
        """
        self.name = name
        self.num_stocks = num_stocks
        self.current_portfolio = []
        self.performance_history = []
        
    @abstractmethod
    def select_stocks(self, features: Dict[str, pd.Series]) -> List[str]:
        """
        Select stocks based on strategy logic
        
        Args:
            features: Dictionary mapping ticker to features for current week
            
        Returns:
            List of selected stock tickers
        """
        pass
    
    def calculate_portfolio_return(self, selected_stocks: List[str], 
                                   next_week_data: Dict[str, pd.Series]) -> float:
        """
        Calculate portfolio return for the week
        
        Args:
            selected_stocks: List of tickers in portfolio
            next_week_data: Dictionary with next week's return for each stock
            
        Returns:
            Portfolio return (equal weighted)
        """
        if not selected_stocks:
            return 0.0
        
        returns = []
        for ticker in selected_stocks:
            if ticker in next_week_data and 'returns' in next_week_data[ticker]:
                ret = next_week_data[ticker]['returns']
                if pd.notna(ret):
                    returns.append(ret)
        
        if not returns:
            return 0.0
        
        # Equal weight portfolio
        portfolio_return = sum(returns) / len(returns)
        return portfolio_return
    
    def record_performance(self, weekly_return: float, week_date):
        """
        Record performance for analysis
        
        Args:
            weekly_return: Return for the week
            week_date: Date of the week
        """
        self.performance_history.append({
            'date': week_date,
            'return': weekly_return,
            'portfolio': self.current_portfolio.copy()
        })
    
    def get_performance_stats(self) -> Dict:
        """
        Calculate performance statistics
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.performance_history:
            return {}
        
        returns = [p['return'] for p in self.performance_history]
        
        stats = {
            'total_return': sum(returns),
            'avg_weekly_return': sum(returns) / len(returns),
            'std_dev': pd.Series(returns).std(),
            'sharpe_ratio': (sum(returns) / len(returns)) / (pd.Series(returns).std() + 1e-6),
            'num_weeks': len(returns),
            'win_rate': sum(1 for r in returns if r > 0) / len(returns)
        }
        
        return stats
    
    def reset(self):
        """Reset strategy state"""
        self.current_portfolio = []
        self.performance_history = []
    
    def __str__(self):
        return f"{self.name} Strategy"
