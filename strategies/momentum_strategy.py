"""
Momentum Trading Strategy
Selects stocks with highest recent momentum
Performs best during bull markets and uptrends
"""

import pandas as pd
import numpy as np
from typing import List, Dict
from strategies.base_strategy import BaseStrategy


class MomentumStrategy(BaseStrategy):
    """
    Momentum Strategy: Buy stocks with highest recent price momentum
    
    Logic:
    - Ranks stocks by 4-week momentum (returns over last 4 weeks)
    - Selects top N stocks with highest momentum
    - Works best when market is trending upward
    """
    
    def __init__(self, num_stocks: int = 10, lookback: int = 4):
        """
        Initialize Momentum Strategy
        
        Args:
            num_stocks: Number of stocks to hold
            lookback: Lookback period in weeks for momentum calculation
        """
        super().__init__(name="Momentum", num_stocks=num_stocks)
        self.lookback = lookback
        
    def select_stocks(self, features: Dict[str, pd.Series]) -> List[str]:
        """
        Select stocks with highest momentum
        
        Args:
            features: Dictionary mapping ticker to features
            
        Returns:
            List of selected stock tickers
        """
        momentum_scores = {}
        
        for ticker, stock_features in features.items():
            # Check if momentum data is available
            momentum_col = f'momentum_{self.lookback}w'
            if momentum_col in stock_features and pd.notna(stock_features[momentum_col]):
                momentum = stock_features[momentum_col]
                
                # Additional filter: price should be above moving average
                if 'price_to_sma4' in stock_features and pd.notna(stock_features['price_to_sma4']):
                    if stock_features['price_to_sma4'] > 1.0:  # Price above MA
                        momentum_scores[ticker] = momentum
                else:
                    momentum_scores[ticker] = momentum
        
        # Sort by momentum and select top N
        sorted_stocks = sorted(momentum_scores.items(), key=lambda x: x[1], reverse=True)
        selected = [ticker for ticker, _ in sorted_stocks[:self.num_stocks]]
        
        self.current_portfolio = selected
        return selected
    
    def get_strategy_signal_strength(self, features: Dict[str, pd.Series]) -> float:
        """
        Calculate how favorable current market conditions are for this strategy
        
        Args:
            features: Current market features
            
        Returns:
            Signal strength (0 to 1)
        """
        # Count stocks with positive momentum
        positive_momentum = 0
        total = 0
        
        for ticker, stock_features in features.items():
            momentum_col = f'momentum_{self.lookback}w'
            if momentum_col in stock_features and pd.notna(stock_features[momentum_col]):
                total += 1
                if stock_features[momentum_col] > 0:
                    positive_momentum += 1
        
        if total == 0:
            return 0.5
        
        # High signal when many stocks have positive momentum (bull market)
        return positive_momentum / total


if __name__ == "__main__":
    # Test the strategy
    strategy = MomentumStrategy(num_stocks=5)
    print(f"Strategy: {strategy}")
    print(f"Looking for top {strategy.num_stocks} momentum stocks")
