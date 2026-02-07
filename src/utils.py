import pandas as pd
import numpy as np
from typing import List, Tuple
from datetime import datetime, timedelta
from .data_structures import Trade, TradeSide


class DataLoader:
    """Load and preprocess trade data from various sources"""
    
    @staticmethod
    def from_csv(filepath: str, 
                 timestamp_col: str = 'timestamp',
                 price_col: str = 'price',
                 size_col: str = 'size',
                 side_col: str = 'side',
                 bar_interval: str = '1Min') -> List[List[Trade]]:
        """
        Load trades from CSV and aggregate into bars.
        
        Expected CSV format:
        timestamp,price,size,side
        2024-01-01 09:30:00,100.50,500,BID
        2024-01-01 09:30:01,100.51,300,ASK
        """
        df = pd.read_csv(filepath)
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.sort_values(timestamp_col)
        
        # Create side mapping
        side_map = {
            'BID': TradeSide.BID, 'BUY': TradeSide.BID, '1': TradeSide.BID,
            'ASK': TradeSide.ASK, 'SELL': TradeSide.ASK, '-1': TradeSide.ASK
        }
        df['side_enum'] = df[side_col].map(side_map).fillna(TradeSide.NEUTRAL)
        
        # Group into bars
        df = df.set_index(timestamp_col)
        bars = []
        
        for timestamp, group in df.groupby(pd.Grouper(freq=bar_interval)):
            if len(group) == 0:
                continue
            
            trades = [
                Trade(
                    timestamp=timestamp,
                    price=row[price_col],
                    size=row[size_col],
                    side=row['side_enum']
                )
                for _, row in group.iterrows()
            ]
            bars.append(trades)
        
        return bars
    
    @staticmethod
    def from_dataframe(df: pd.DataFrame,
                       bar_interval: str = '1Min') -> List[List[Trade]]:
        """Convert DataFrame with trades to bar format"""
        required_cols = ['timestamp', 'price', 'size']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"DataFrame must contain columns: {required_cols}")
        
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        
        # Determine side if not present
        if 'side' not in df.columns:
            df['side'] = DataLoader._classify_sides(df['price'])
        
        return DataLoader.from_csv_buffer(df, bar_interval)
    
    @staticmethod
    def _classify_sides(prices: pd.Series) -> List[TradeSide]:
        """Classify trade sides using tick rule"""
        sides = [TradeSide.NEUTRAL]
        
        for i in range(1, len(prices)):
            if prices.iloc[i] > prices.iloc[i-1]:
                sides.append(TradeSide.BID)
            elif prices.iloc[i] < prices.iloc[i-1]:
                sides.append(TradeSide.ASK)
            else:
                sides.append(sides[-1])  # Carry forward previous side
        
        return sides
    
    @staticmethod
    def generate_synthetic(n_bars: int = 1000,
                          trend_cycle: int = 50,
                          volatility: float = 0.02) -> List[List[Trade]]:
        """
        Generate synthetic trade data for testing.
        Simulates mean-reverting trend with noise.
        """
        np.random.seed(42)
        bars = []
        price = 100.0
        base_volume = 1000
        
        for i in range(n_bars):
            # Generate trend
            trend = np.sin(i / trend_cycle * 2 * np.pi) * 0.1
            noise = np.random.randn() * volatility
            
            n_trades = np.random.poisson(20)
            trades = []
            
            for j in range(n_trades):
                # Determine if buy or sell pressure
                buy_prob = 0.5 + trend * 2
                is_buy = np.random.random() < buy_prob
                
                if is_buy:
                    price += abs(np.random.randn() * 0.01)
                    side = TradeSide.BID
                else:
                    price -= abs(np.random.randn() * 0.01)
                    side = TradeSide.ASK
                
                size = np.random.lognormal(2, 0.5) * base_volume
                
                trades.append(Trade(
                    timestamp=datetime.now() + timedelta(minutes=i),
                    price=round(price, 2),
                    size=round(size, 2),
                    side=side
                ))
            
            bars.append(trades)
        
        return bars
