"""
Data Loader Module for Nifty 50 Stock Data
Fetches and processes stock data using yfinance
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional


class Nifty50DataLoader:
    """Loads and processes Nifty 50 stock data"""
    
    # Nifty 50 constituent tickers (with .NS suffix for NSE)
    NIFTY50_TICKERS = [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
        "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
        "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
        "TITAN.NS", "BAJFINANCE.NS", "ULTRACEMCO.NS", "NESTLEIND.NS", "WIPRO.NS",
        "HCLTECH.NS", "ONGC.NS", "NTPC.NS", "POWERGRID.NS", "TATAMTRDVR.NS",
        "JSWSTEEL.NS", "M&M.NS", "TECHM.NS", "COALINDIA.NS", "BAJAJFINSV.NS",
        "TATASTEEL.NS", "ADANIPORTS.NS", "HINDALCO.NS", "INDUSINDBK.NS", "DIVISLAB.NS",
        "BRITANNIA.NS", "CIPLA.NS", "DRREDDY.NS", "GRASIM.NS", "EICHERMOT.NS",
        "APOLLOHOSP.NS", "BPCL.NS", "HEROMOTOCO.NS", "SHREECEM.NS", "UPL.NS",
        "BAJAJ-AUTO.NS", "TATACONSUM.NS", "ADANIENT.NS", "SBILIFE.NS", "HDFCLIFE.NS"
    ]
    
    DATA_DIR = "data"
    DAILY_DATA_FILE = "data/nifty50_daily.csv"
    WEEKLY_DATA_FILE = "data/nifty50_weekly.csv"
    
    def __init__(self, weeks: int = 52):
        """
        Initialize data loader
        
        Args:
            weeks: Number of weeks of historical data to fetch
        """
        self.weeks = weeks
        self.data = None
        self.weekly_data = None
        
        # Create data directory if it doesn't exist
        if not os.path.exists(self.DATA_DIR):
            os.makedirs(self.DATA_DIR)
        
    def save_to_csv(self):
        """Save daily and weekly data to CSV files"""
        if self.data is None:
            print("No data to save")
            return
        
        # Save daily data
        daily_combined = {}
        for ticker, df in self.data.items():
            for col in df.columns:
                daily_combined[f"{ticker}_{col}"] = df[col]
        
        daily_df = pd.DataFrame(daily_combined)
        daily_df.to_csv(self.DAILY_DATA_FILE)
        print(f"✓ Saved daily data to {self.DAILY_DATA_FILE}")
        
        # Save weekly data
        if self.weekly_data is None:
            self.convert_to_weekly()
        
        weekly_combined = {}
        for ticker, df in self.weekly_data.items():
            for col in df.columns:
                weekly_combined[f"{ticker}_{col}"] = df[col]
        
        weekly_df = pd.DataFrame(weekly_combined)
        weekly_df.to_csv(self.WEEKLY_DATA_FILE)
        print(f"✓ Saved weekly data to {self.WEEKLY_DATA_FILE}")
    
    def load_from_csv(self) -> bool:
        """Load data from CSV files"""
        try:
            # Load daily data
            if os.path.exists(self.DAILY_DATA_FILE):
                print(f"Loading data from {self.DAILY_DATA_FILE}...")
                daily_df = pd.read_csv(self.DAILY_DATA_FILE, index_col=0, parse_dates=True)
                
                # Reconstruct data dictionary
                self.data = {}
                for ticker in self.NIFTY50_TICKERS:
                    cols = [col for col in daily_df.columns if col.startswith(f"{ticker}_")]
                    if cols:
                        ticker_df = daily_df[cols].copy()
                        ticker_df.columns = [col.replace(f"{ticker}_", "") for col in cols]
                        ticker_df = ticker_df.dropna(how='all')
                        if not ticker_df.empty:
                            self.data[ticker] = ticker_df
                
                print(f"✓ Loaded daily data for {len(self.data)} stocks")
            
            # Load weekly data
            if os.path.exists(self.WEEKLY_DATA_FILE):
                print(f"Loading data from {self.WEEKLY_DATA_FILE}...")
                weekly_df = pd.read_csv(self.WEEKLY_DATA_FILE, index_col=0, parse_dates=True)
                
                # Reconstruct weekly data dictionary
                self.weekly_data = {}
                for ticker in self.NIFTY50_TICKERS:
                    cols = [col for col in weekly_df.columns if col.startswith(f"{ticker}_")]
                    if cols:
                        ticker_df = weekly_df[cols].copy()
                        ticker_df.columns = [col.replace(f"{ticker}_", "") for col in cols]
                        ticker_df = ticker_df.dropna(how='all')
                        if not ticker_df.empty:
                            self.weekly_data[ticker] = ticker_df
                
                print(f"✓ Loaded weekly data for {len(self.weekly_data)} stocks")
                
                # Get date range
                if self.weekly_data:
                    first_ticker = list(self.weekly_data.keys())[0]
                    start = self.weekly_data[first_ticker].index[0].strftime('%Y-%m-%d')
                    end = self.weekly_data[first_ticker].index[-1].strftime('%Y-%m-%d')
                    print(f"Date range: {start} to {end}")
                    print(f"Number of weeks: {len(self.weekly_data[first_ticker])}")
                
                return True
            
            return False
            
        except Exception as e:
            print(f"Error loading from CSV: {e}")
            return False
    
    def fetch_data(self, start_date: str = None, end_date: str = None, use_saved: bool = True) -> pd.DataFrame:
        """
        Fetch historical data for all Nifty 50 stocks
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            use_saved: Use saved CSV data if available (set to False to download fresh)
            
        Returns:
            DataFrame with historical price data
        """
        # Try to load from saved CSV first
        if use_saved and os.path.exists(self.WEEKLY_DATA_FILE):
            if self.load_from_csv():
                return self.data
            else:
                print("Failed to load saved data, downloading fresh...")
        
        # Download fresh data
        print("\nDownloading fresh data from Yahoo Finance...")
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        if start_date is None:
            # Calculate start date based on weeks
            start_date = (datetime.now() - timedelta(weeks=self.weeks + 4)).strftime('%Y-%m-%d')
        
        print(f"Date range: {start_date} to {end_date}")
        
        all_data = {}
        failed_tickers = []
        
        for ticker in self.NIFTY50_TICKERS:
            try:
                print(f"Downloading {ticker}...", end=" ")
                stock = yf.Ticker(ticker)
                df = stock.history(start=start_date, end=end_date, interval='1d')
                
                if not df.empty:
                    all_data[ticker] = df
                    print("✓")
                else:
                    print("✗ (No data)")
                    failed_tickers.append(ticker)
            except Exception as e:
                print(f"✗ (Error: {e})")
                failed_tickers.append(ticker)
        
        if failed_tickers:
            print(f"\n⚠ Failed to fetch: {', '.join(failed_tickers)}")
        
        self.data = all_data
        
        # Save to CSV
        if all_data:
            print(f"\n✓ Successfully fetched {len(all_data)} stocks")
            self.save_to_csv()
        
        return all_data
    
    def convert_to_weekly(self) -> pd.DataFrame:
        """
        Convert daily data to weekly data (week ending Friday)
        
        Returns:
            DataFrame with weekly OHLCV data for all stocks
        """
        if self.data is None:
            raise ValueError("No data loaded. Call fetch_data() first.")
        
        weekly_data = {}
        
        for ticker, df in self.data.items():
            if df.empty:
                continue
                
            # Resample to weekly data (week ending on Friday)
            weekly = df.resample('W-FRI').agg({
                'Open': 'first',
                'High': 'max',
                'Low': 'min',
                'Close': 'last',
                'Volume': 'sum'
            })
            
            # Remove rows with NaN values
            weekly = weekly.dropna()
            
            weekly_data[ticker] = weekly
        
        self.weekly_data = weekly_data
        return weekly_data
    
    def calculate_features(self) -> pd.DataFrame:
        """
        Calculate technical features for all stocks
        
        Returns:
            DataFrame with calculated features for all stocks
        """
        if self.weekly_data is None:
            self.convert_to_weekly()
        
        features = {}
        
        for ticker, df in self.weekly_data.items():
            if len(df) < 20:  # Need minimum data for calculations
                continue
            
            stock_features = pd.DataFrame(index=df.index)
            
            # Weekly returns
            stock_features['returns'] = df['Close'].pct_change()
            
            # Momentum indicators
            stock_features['momentum_4w'] = df['Close'].pct_change(periods=4)
            stock_features['momentum_12w'] = df['Close'].pct_change(periods=12)
            
            # Moving averages
            stock_features['sma_4'] = df['Close'].rolling(window=4).mean()
            stock_features['sma_12'] = df['Close'].rolling(window=12).mean()
            stock_features['price_to_sma4'] = df['Close'] / stock_features['sma_4']
            stock_features['price_to_sma12'] = df['Close'] / stock_features['sma_12']
            
            # Volatility (rolling standard deviation of returns)
            stock_features['volatility_4w'] = stock_features['returns'].rolling(window=4).std()
            stock_features['volatility_12w'] = stock_features['returns'].rolling(window=12).std()
            
            # RSI (Relative Strength Index)
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            stock_features['rsi'] = 100 - (100 / (1 + rs))
            
            # Volume metrics
            stock_features['volume'] = df['Volume']
            stock_features['volume_sma'] = df['Volume'].rolling(window=4).mean()
            
            # Price
            stock_features['close'] = df['Close']
            
            features[ticker] = stock_features
        
        # Combine all features into a multi-level DataFrame
        combined_features = pd.concat(features, axis=1)
        
        return combined_features
    
    def get_latest_week_features(self) -> Dict[str, pd.Series]:
        """
        Get features for the latest week for all stocks
        
        Returns:
            Dictionary mapping ticker to its latest features
        """
        all_features = self.calculate_features()
        
        latest_features = {}
        for ticker in self.NIFTY50_TICKERS:
            if ticker in all_features.columns.get_level_values(0):
                latest = all_features[ticker].iloc[-1]
                if not latest.isna().all():
                    latest_features[ticker] = latest
        
        return latest_features
    
    def save_data(self, filepath: str = "data/nifty50_data.csv"):
        """
        Save processed data to CSV
        
        Args:
            filepath: Path to save the data
        """
        if self.weekly_data is None:
            self.convert_to_weekly()
        
        # Combine all weekly data
        combined = pd.concat(self.weekly_data, axis=1)
        combined.to_csv(filepath)
        print(f"Data saved to {filepath}")
    
    def load_data(self, filepath: str = "data/nifty50_data.csv"):
        """
        Load processed data from CSV
        
        Args:
            filepath: Path to load the data from
        """
        df = pd.read_csv(filepath, index_col=0, parse_dates=True, header=[0, 1])
        
        # Convert back to dictionary format
        self.weekly_data = {}
        for ticker in df.columns.get_level_values(0).unique():
            self.weekly_data[ticker] = df[ticker]
        
        print(f"Data loaded from {filepath}")


if __name__ == "__main__":
    # Example usage
    loader = Nifty50DataLoader(weeks=52)
    loader.fetch_data()
    weekly = loader.convert_to_weekly()
    features = loader.calculate_features()
    
    print(f"\nLoaded data for {len(weekly)} stocks")
    print(f"Date range: {list(weekly.values())[0].index[0]} to {list(weekly.values())[0].index[-1]}")
    print(f"Number of weeks: {len(list(weekly.values())[0])}")
