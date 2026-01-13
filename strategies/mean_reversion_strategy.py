"""
Mean Reversion Trading Strategy
Selects oversold stocks that are likely to bounce back
Performs best after market down weeks
"""

import pandas as pd
import numpy as np
from typing import List, Dict
from strategies.base_strategy import BaseStrategy


class MeanReversionStrategy(BaseStrategy):
    """
    Mean Reversion Strategy: Buy oversold stocks expecting bounce back
    
    Logic:
    - Identifies stocks trading below their moving average
    - Selects most oversold stocks (lowest price-to-MA ratio)
    - Also considers RSI for oversold conditions
    - Works best after down weeks when stocks are oversold
    """
    
    def __init__(self, num_stocks: int = 10, oversold_threshold: float = 0.95, rsi_threshold: float = 40):
        """
        Initialize Mean Reversion Strategy
        
        Args:
            num_stocks: Number of stocks to hold
            oversold_threshold: Price/SMA ratio threshold (below this is oversold)
            rsi_threshold: RSI below this value indicates oversold
        """
        super().__init__(name="MeanReversion", num_stocks=num_stocks)
        self.oversold_threshold = oversold_threshold
        self.rsi_threshold = rsi_threshold
        
    def select_stocks(self, features: Dict[str, pd.Series]) -> List[str]:
        """
        Select most oversold stocks
        
        Args:
            features: Dictionary mapping ticker to features
            
        Returns:
            List of selected stock tickers
        """
        oversold_scores = {}
        
        for ticker, stock_features in features.items():
            # Check if stock is oversold based on price-to-MA ratio
            if 'price_to_sma4' in stock_features and pd.notna(stock_features['price_to_sma4']):
                price_to_ma = stock_features['price_to_sma4']
                
                # Stock is oversold if trading below moving average
                if price_to_ma < self.oversold_threshold:
                    # Lower ratio = more oversold = better for mean reversion
                    oversold_score = 1.0 / price_to_ma
                    
                    # Add RSI filter if available
                    if 'rsi' in stock_features and pd.notna(stock_features['rsi']):
                        rsi = stock_features['rsi']
                        if rsi < self.rsi_threshold:
                            # Boost score for low RSI (oversold)
                            oversold_score *= (1 + (self.rsi_threshold - rsi) / 100)
                    
                    # Additional check: stock shouldn't be in severe downtrend
                    if 'momentum_4w' in stock_features and pd.notna(stock_features['momentum_4w']):
                        momentum = stock_features['momentum_4w']
                        # Avoid stocks down more than 20% in 4 weeks (might be fundamental issues)
                        if momentum > -0.20:
                            oversold_scores[ticker] = oversold_score
                    else:
                        oversold_scores[ticker] = oversold_score
        
        # Sort by oversold score and select top N
        sorted_stocks = sorted(oversold_scores.items(), key=lambda x: x[1], reverse=True)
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
        # Count stocks that are oversold
        oversold_count = 0
        total = 0
        
        for ticker, stock_features in features.items():
            if 'price_to_sma4' in stock_features and pd.notna(stock_features['price_to_sma4']):
                total += 1
                if stock_features['price_to_sma4'] < self.oversold_threshold:
                    oversold_count += 1
        
        if total == 0:
            return 0.5
        
        # High signal when many stocks are oversold (market correction)
        return oversold_count / total


if __name__ == "__main__":
    # Test the strategy
    strategy = MeanReversionStrategy(num_stocks=5)
    print(f"Strategy: {strategy}")
    print(f"Looking for top {strategy.num_stocks} oversold stocks")
    print(f"Oversold threshold: {strategy.oversold_threshold}")
