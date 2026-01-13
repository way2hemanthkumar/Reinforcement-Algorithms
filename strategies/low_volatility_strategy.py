"""
Low Volatility Trading Strategy
Selects stocks with lowest volatility for stable returns
Performs best during sideways/uncertain markets
"""

import pandas as pd
import numpy as np
from typing import List, Dict
from strategies.base_strategy import BaseStrategy


class LowVolatilityStrategy(BaseStrategy):
    """
    Low Volatility Strategy: Buy stocks with lowest volatility
    
    Logic:
    - Selects stocks with lowest recent volatility
    - Prefers defensive, stable stocks
    - Works best in sideways or uncertain markets
    - Acts as risk-reduction strategy
    """
    
    def __init__(self, num_stocks: int = 10, lookback: int = 12):
        """
        Initialize Low Volatility Strategy
        
        Args:
            num_stocks: Number of stocks to hold
            lookback: Lookback period in weeks for volatility calculation
        """
        super().__init__(name="LowVolatility", num_stocks=num_stocks)
        self.lookback = lookback
        
    def select_stocks(self, features: Dict[str, pd.Series]) -> List[str]:
        """
        Select stocks with lowest volatility
        
        Args:
            features: Dictionary mapping ticker to features
            
        Returns:
            List of selected stock tickers
        """
        volatility_scores = {}
        
        for ticker, stock_features in features.items():
            # Use 12-week volatility for more stable estimate
            vol_col = f'volatility_{self.lookback}w'
            if vol_col in stock_features and pd.notna(stock_features[vol_col]):
                volatility = stock_features[vol_col]
                
                # Lower volatility = better for this strategy
                # Also filter out stocks with zero/very low volatility (might be illiquid)
                if volatility > 0.001:  # Minimum threshold
                    volatility_scores[ticker] = volatility
        
        # Sort by volatility (ascending) and select top N with lowest volatility
        sorted_stocks = sorted(volatility_scores.items(), key=lambda x: x[1])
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
        # Calculate average market volatility
        volatilities = []
        
        for ticker, stock_features in features.items():
            vol_col = f'volatility_{self.lookback}w'
            if vol_col in stock_features and pd.notna(stock_features[vol_col]):
                volatilities.append(stock_features[vol_col])
        
        if not volatilities:
            return 0.5
        
        avg_vol = np.mean(volatilities)
        
        # High signal when market volatility is high (defensive positioning needed)
        # Normalize: typical weekly volatility is 0.01-0.05
        # Higher volatility = more favorable for defensive strategy
        signal = min(avg_vol / 0.05, 1.0)
        
        return signal
    
    def calculate_portfolio_return(self, selected_stocks: List[str], 
                                   next_week_data: Dict[str, pd.Series]) -> float:
        """
        Calculate portfolio return with slightly conservative allocation
        
        Args:
            selected_stocks: List of tickers in portfolio
            next_week_data: Dictionary with next week's return for each stock
            
        Returns:
            Portfolio return (equal weighted with slight cash buffer)
        """
        base_return = super().calculate_portfolio_return(selected_stocks, next_week_data)
        
        # Apply 80% equity, 20% cash allocation (defensive positioning)
        # Simulate by reducing returns by 20%
        adjusted_return = base_return * 0.80
        
        return adjusted_return


if __name__ == "__main__":
    # Test the strategy
    strategy = LowVolatilityStrategy(num_stocks=5)
    print(f"Strategy: {strategy}")
    print(f"Looking for top {strategy.num_stocks} low volatility stocks")
