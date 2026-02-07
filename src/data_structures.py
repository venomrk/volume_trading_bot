from enum import Enum
from dataclasses import dataclass
from datetime import datetime
from typing import Dict


class TradeSide(Enum):
    BID = 1      # Buying pressure
    ASK = -1     # Selling pressure
    NEUTRAL = 0


@dataclass(frozen=True)
class Trade:
    """Immutable trade tick"""
    timestamp: datetime
    price: float
    size: float
    side: TradeSide
    
    def __post_init__(self):
        if self.size <= 0:
            raise ValueError("Trade size must be positive")
        if self.price <= 0:
            raise ValueError("Trade price must be positive")


@dataclass
class VolumeSignal:
    """Output signal from prediction engine"""
    timestamp: datetime
    price: float
    volume_imbalance: float
    ofi: float
    vwap_deviation: float
    cumulative_delta: float
    volume_profile_score: float
    predicted_direction: int      # 1=UP, -1=DOWN, 0=NEUTRAL
    confidence: float
    features: Dict[str, float]
