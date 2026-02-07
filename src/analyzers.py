import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from .data_structures import Trade, TradeSide


class VolumeProfileAnalyzer:
    """
    Analyzes volume distribution at price levels.
    Identifies Point of Control (POC) and Value Areas.
    """
    
    def __init__(self, num_bins: int = 20):
        self.num_bins = num_bins
        self.poc_price: float = 0.0
        self.value_area_high: float = 0.0
        self.value_area_low: float = 0.0
        
    def analyze(self, trades: List[Trade]) -> Dict[str, float]:
        """Calculate volume profile metrics from trade list"""
        if len(trades) < 10:
            return self._empty_metrics()
        
        # Create DataFrame for analysis
        df = pd.DataFrame([
            {'price': t.price, 'volume': t.size, 'side': t.side.value}
            for t in trades
        ])
        
        # Build volume profile (histogram)
        price_bins = pd.cut(df['price'], bins=self.num_bins)
        volume_profile = df.groupby(price_bins, observed=False)['volume'].sum()
        
        if volume_profile.empty:
            return self._empty_metrics()
        
        # Calculate Point of Control (most traded price)
        poc_bin = volume_profile.idxmax()
        self.poc_price = (poc_bin.left + poc_bin.right) / 2
        
        # Calculate Value Area (70% of volume)
        total_volume = volume_profile.sum()
        sorted_profile = volume_profile.sort_values(ascending=False)
        cumsum = sorted_profile.cumsum()
        value_area_bins = cumsum[cumsum <= total_volume * 0.7].index
        
        if len(value_area_bins) > 0:
            self.value_area_high = max(b.right for b in value_area_bins)
            self.value_area_low = min(b.left for b in value_area_bins)
        
        current_price = trades[-1].price
        
        return {
            'poc_distance': (current_price - self.poc_price) / self.poc_price,
            'value_area_high': self.value_area_high,
            'value_area_low': self.value_area_low,
            'profile_skew': self._calc_skew(volume_profile),
            'volume_concentration': self._calc_concentration(volume_profile)
        }
    
    def _calc_skew(self, profile: pd.Series) -> float:
        """Calculate skewness of volume distribution"""
        centers = [(b.left + b.right) / 2 for b in profile.index]
        weights = profile.values
        
        if len(centers) < 2 or weights.sum() == 0:
            return 0.0
        
        mean = np.average(centers, weights=weights)
        variance = np.average((np.array(centers) - mean) ** 2, weights=weights)
        
        if variance == 0:
            return 0.0
        
        std = np.sqrt(variance)
        skew = np.average(((np.array(centers) - mean) / std) ** 3, weights=weights)
        return float(skew)
    
    def _calc_concentration(self, profile: pd.Series) -> float:
        """Calculate how concentrated volume is at POC"""
        if profile.sum() == 0:
            return 0.0
        return float(profile.max() / profile.sum())
    
    def _empty_metrics(self) -> Dict[str, float]:
        return {
            'poc_distance': 0.0,
            'value_area_high': 0.0,
            'value_area_low': 0.0,
            'profile_skew': 0.0,
            'volume_concentration': 0.0
        }


class OrderFlowImbalance:
    """
    Calculates OFI metrics to measure buying vs selling aggression.
    Tracks cumulative delta and multi-timeframe OFI.
    """
    
    def __init__(self, windows: List[int] = None):
        self.windows = windows or [5, 10, 20, 50]
        self.trade_history: List[Trade] = []
        self.cumulative_delta: float = 0.0
        self.last_price: float = 0.0
        
    def update(self, new_trades: List[Trade]) -> Dict[str, float]:
        """Process new trades and calculate OFI metrics"""
        
        # Classify trades using tick rule
        for trade in new_trades:
            if self.last_price == 0:
                side = TradeSide.NEUTRAL
            elif trade.price > self.last_price:
                side = TradeSide.BID
            elif trade.price < self.last_price:
                side = TradeSide.ASK
            else:
                # Price unchanged - inherit previous side or use size-weighted logic
                side = self.trade_history[-1].side if self.trade_history else TradeSide.NEUTRAL
            
            # Update trade side (create new Trade with corrected side)
            trade = Trade(
                timestamp=trade.timestamp,
                price=trade.price,
                size=trade.size,
                side=side
            )
            
            self.trade_history.append(trade)
            self.cumulative_delta += trade.side.value * trade.size
            self.last_price = trade.price
        
        # Keep history manageable
        max_window = max(self.windows)
        if len(self.trade_history) > max_window * 3:
            self.trade_history = self.trade_history[-max_window * 2:]
        
        # Calculate metrics
        return self._calculate_metrics()
    
    def _calculate_metrics(self) -> Dict[str, float]:
        """Calculate OFI for all time windows"""
        if len(self.trade_history) < 2:
            return {'cumulative_delta': 0.0, 'delta_change': 0.0}
        
        # Recent trades only
        new_trades = self.trade_history[-max(self.windows):]
        
        bid_vol = sum(t.size for t in new_trades if t.side == TradeSide.BID)
        ask_vol = sum(t.size for t in new_trades if t.side == TradeSide.ASK)
        total_vol = bid_vol + ask_vol
        
        metrics = {
            'cumulative_delta': self.cumulative_delta,
            'delta_change': bid_vol - ask_vol,
            'bid_ask_ratio': bid_vol / ask_vol if ask_vol > 0 else 999.0,
            'total_volume': total_vol
        }
        
        # Calculate OFI for each window
        for window in self.windows:
            if len(self.trade_history) >= window:
                window_trades = self.trade_history[-window:]
                ofi = self._calc_ofi(window_trades)
                metrics[f'ofi_{window}'] = ofi
        
        return metrics
    
    def _calc_ofi(self, trades: List[Trade]) -> float:
        """Calculate Order Flow Imbalance for trade window"""
        if not trades:
            return 0.0
        
        total_vol = sum(t.size for t in trades)
        if total_vol == 0:
            return 0.0
        
        signed_vol = sum(t.side.value * t.size for t in trades)
        return signed_vol / total_vol


class LiquidityAnalyzer:
    """
    Analyzes order book depth and spread metrics.
    Requires order book snapshots (bids/asks).
    """
    
    def __init__(self):
        self.spread_history: List[float] = []
        
    def analyze(self, 
                bids: List[Tuple[float, float]], 
                asks: List[Tuple[float, float]], 
                mid_price: float) -> Dict[str, float]:
        """
        Calculate liquidity metrics from order book.
        bids/asks: List of (price, size) tuples
        """
        if not bids or not asks:
            return self._empty_liquidity()
        
        best_bid = max(bids, key=lambda x: x[0])[0]
        best_ask = min(asks, key=lambda x: x[0])[0]
        spread = best_ask - best_bid
        spread_bps = (spread / mid_price) * 10000
        
        # Depth within 1% of mid price
        depth_range = mid_price * 0.01
        bid_depth = sum(size for price, size in bids 
                       if mid_price - price <= depth_range)
        ask_depth = sum(size for price, size in asks 
                       if price - mid_price <= depth_range)
        
        total_depth = bid_depth + ask_depth
        depth_imbalance = ((bid_depth - ask_depth) / total_depth 
                          if total_depth > 0 else 0)
        
        # Liquidity score (0-1, higher = more liquid)
        liquidity_score = 1.0 / (1.0 + spread_bps / 10)
        
        return {
            'spread_bps': spread_bps,
            'bid_depth_1pct': bid_depth,
            'ask_depth_1pct': ask_depth,
            'depth_imbalance': depth_imbalance,
            'liquidity_score': liquidity_score,
            'best_bid': best_bid,
            'best_ask': best_ask
        }
    
    def _empty_liquidity(self) -> Dict[str, float]:
        return {
            'spread_bps': 0.0,
            'bid_depth_1pct': 0.0,
            'ask_depth_1pct': 0.0,
            'depth_imbalance': 0.0,
            'liquidity_score': 1.0,
            'best_bid': 0.0,
            'best_ask': 0.0
        }
