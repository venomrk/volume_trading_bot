import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from .data_structures import Trade, VolumeSignal
from .analyzers import VolumeProfileAnalyzer, OrderFlowImbalance, LiquidityAnalyzer


class FeatureEngineer:
    """Combines all analyzers to generate feature vector"""
    
    def __init__(self):
        self.volume_profile = VolumeProfileAnalyzer()
        self.order_flow = OrderFlowImbalance()
        self.liquidity = LiquidityAnalyzer()
        self.price_history: List[float] = []
        self.vwap_history: List[float] = []
        
    def generate(self, 
                 trades: List[Trade],
                 order_book: Optional[Dict] = None) -> Dict[str, float]:
        """Generate complete feature set from trades"""
        
        if len(trades) < 5:
            return {}
        
        current_price = trades[-1].price
        self.price_history.append(current_price)
        
        # Keep price history bounded
        if len(self.price_history) > 100:
            self.price_history = self.price_history[-50:]
        
        # Get features from analyzers
        vol_profile_features = self.volume_profile.analyze(trades)
        ofi_features = self.order_flow.update(trades)
        
        # Calculate VWAP
        vwap = self._calc_vwap(trades)
        vwap_dev = (current_price - vwap) / vwap if vwap > 0 else 0
        
        # Price dynamics
        price_features = self._calc_price_features()
        
        # Volume dynamics
        volume_features = self._calc_volume_features(trades)
        
        # Combine all features
        features = {
            **vol_profile_features,
            **ofi_features,
            'vwap': vwap,
            'vwap_deviation': vwap_dev,
            **price_features,
            **volume_features,
            'current_price': current_price,
            'timestamp': trades[-1].timestamp.isoformat()
        }
        
        # Add liquidity if order book provided
        if order_book:
            liq_features = self.liquidity.analyze(
                order_book.get('bids', []),
                order_book.get('asks', []),
                current_price
            )
            features.update(liq_features)
        
        return features
    
    def _calc_vwap(self, trades: List[Trade], window: int = 20) -> float:
        """Calculate Volume Weighted Average Price"""
        recent = trades[-window:] if len(trades) >= window else trades
        total_value = sum(t.price * t.size for t in recent)
        total_volume = sum(t.size for t in recent)
        return total_value / total_volume if total_volume > 0 else 0.0
    
    def _calc_price_features(self) -> Dict[str, float]:
        """Calculate price momentum features"""
        if len(self.price_history) < 3:
            return {
                'price_velocity': 0.0,
                'price_acceleration': 0.0,
                'price_range': 0.0
            }
        
        # Calculate log returns
        prices = np.array(self.price_history[-20:])
        if np.any(prices <= 0):
            return {
                'price_velocity': 0.0,
                'price_acceleration': 0.0,
                'price_range': 0.0
            }
            
        log_prices = np.log(prices)
        returns = np.diff(log_prices)
        
        velocity = np.mean(returns[-3:]) if len(returns) >= 3 else 0.0
        acceleration = (returns[-1] - returns[-2]) if len(returns) >= 2 else 0.0
        price_range = (prices.max() - prices.min()) / prices.mean()
        
        return {
            'price_velocity': float(velocity),
            'price_acceleration': float(acceleration),
            'price_range': float(price_range)
        }
    
    def _calc_volume_features(self, trades: List[Trade]) -> Dict[str, float]:
        """Calculate volume momentum features"""
        if len(trades) < 2:
            return {
                'volume_acceleration': 1.0,
                'volume_trend': 0.0,
                'avg_trade_size': 0.0
            }
        
        volumes = [t.size for t in trades[-20:]]
        
        # Volume acceleration (recent vs older)
        if len(volumes) >= 10:
            recent_vol = np.mean(volumes[-5:])
            older_vol = np.mean(volumes[-10:-5])
            acceleration = recent_vol / older_vol if older_vol > 0 else 1.0
        else:
            acceleration = 1.0
        
        # Volume trend
        if len(volumes) >= 5:
            trend = np.polyfit(range(len(volumes)), volumes, 1)[0]
        else:
            trend = 0.0
        
        return {
            'volume_acceleration': float(acceleration),
            'volume_trend': float(trend),
            'avg_trade_size': float(np.mean(volumes)),
            'total_volume': float(sum(volumes))
        }


class VolumeImbalancePredictor:
    """
    Main prediction engine.
    Uses ensemble of volume-based signals to predict direction.
    """
    
    def __init__(self,
                 prediction_horizon: int = 5,
                 confidence_threshold: float = 0.6,
                 stop_loss_pct: float = 0.02,
                 take_profit_pct: float = 0.04):
        
        self.horizon = prediction_horizon
        self.threshold = confidence_threshold
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
        self.feature_engineer = FeatureEngineer()
        self.signal_history: List[VolumeSignal] = []
        
        # Feature weights for scoring
        self.weights = {
            'ofi_10': 0.25,
            'cumulative_delta': 0.20,
            'vwap_deviation': 0.15,
            'bid_ask_ratio': 0.10,
            'volume_acceleration': 0.10,
            'profile_skew': 0.10,
            'depth_imbalance': 0.05,
            'price_velocity': 0.05
        }
        
    def predict(self, 
                trades: List[Trade],
                order_book: Optional[Dict] = None) -> Optional[VolumeSignal]:
        """
        Generate prediction signal from trade data.
        Returns None if insufficient data or low confidence.
        """
        
        # Generate features
        features = self.feature_engineer.generate(trades, order_book)
        
        if not features or 'ofi_10' not in features:
            return None
        
        # Calculate composite score
        score = self._calculate_score(features)
        
        # Determine direction and confidence
        direction = 1 if score > 0 else (-1 if score < 0 else 0)
        raw_confidence = min(abs(score) * 2, 1.0)
        
        # Adjust confidence based on liquidity
        liquidity_penalty = 1 - features.get('liquidity_score', 1.0)
        confidence = raw_confidence * (1 - liquidity_penalty * 0.5)
        
        # Apply threshold
        if confidence < self.threshold:
            direction = 0
        
        # Calculate risk management levels
        current_price = features['current_price']
        stop_loss = current_price * (1 - self.stop_loss_pct * direction) if direction != 0 else 0
        take_profit = current_price * (1 + self.take_profit_pct * direction) if direction != 0 else 0
        
        # Create signal
        signal = VolumeSignal(
            timestamp=trades[-1].timestamp,
            price=current_price,
            volume_imbalance=features.get('ofi_10', 0),
            ofi=features.get('ofi_10', 0),
            vwap_deviation=features.get('vwap_deviation', 0),
            cumulative_delta=features.get('cumulative_delta', 0),
            volume_profile_score=features.get('profile_skew', 0),
            predicted_direction=direction,
            confidence=confidence,
            features={
                **features,
                'raw_score': score,
                'stop_loss_price': stop_loss,
                'take_profit_price': take_profit,
                'liquidity_penalty': liquidity_penalty,
                'risk_reward_ratio': self.take_profit_pct / self.stop_loss_pct
            }
        )
        
        self.signal_history.append(signal)
        return signal
    
    def _calculate_score(self, features: Dict[str, float]) -> float:
        """Calculate weighted prediction score"""
        score = 0.0
        
        # OFI contribution (normalized)
        ofi = features.get('ofi_10', 0)
        score += np.tanh(ofi * 3) * self.weights['ofi_10']
        
        # Cumulative delta (normalized)
        delta = features.get('cumulative_delta', 0)
        score += np.tanh(delta / 10000) * self.weights['cumulative_delta']
        
        # VWAP deviation (mean reversion vs momentum)
        vwap_dev = features.get('vwap_deviation', 0)
        if ofi > 0.3:  # Strong trend - expect momentum
            score += np.tanh(vwap_dev * 3) * self.weights['vwap_deviation']
        else:  # Weak trend - expect mean reversion
            score += -np.tanh(vwap_dev * 5) * self.weights['vwap_deviation']
        
        # Bid/Ask ratio
        ratio = features.get('bid_ask_ratio', 1.0)
        if ratio != float('inf'):
            ratio_score = (ratio - 1) / (ratio + 1)  # Normalize to [-1, 1]
        else:
            ratio_score = 1.0
        score += ratio_score * self.weights['bid_ask_ratio']
        
        # Volume acceleration
        vol_accel = features.get('volume_acceleration', 1.0)
        score += np.tanh((vol_accel - 1) * 5) * self.weights['volume_acceleration']
        
        # Profile skew
        skew = features.get('profile_skew', 0)
        score += np.tanh(skew) * self.weights['profile_skew']
        
        # Depth imbalance (if available)
        depth_imb = features.get('depth_imbalance', 0)
        score += depth_imb * self.weights['depth_imbalance']
        
        # Price velocity confirmation
        velocity = features.get('price_velocity', 0)
        score += np.tanh(velocity * 100) * self.weights['price_velocity']
        
        return score
