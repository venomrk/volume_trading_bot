import json
from typing import List, Dict, Optional
from datetime import datetime
from .data_structures import Trade, TradeSide, VolumeSignal
from .predictor import VolumeImbalancePredictor


class LLMTrainingGenerator:
    """
    Generates instruction-following training data for LLM fine-tuning.
    Format: Alpaca (instruction/input/output)
    """
    
    def __init__(self, predictor: VolumeImbalancePredictor):
        self.predictor = predictor
        
    def generate_dataset(self,
                        trade_sequences: List[List[Trade]],
                        lookahead_bars: int = 5,
                        output_file: str = "training_data.jsonl") -> Dict[str, any]:
        """
        Generate complete training dataset.
        
        Args:
            trade_sequences: List of trade bars (each bar is list of trades)
            lookahead_bars: How many bars ahead to predict
            output_file: Output filename
        """
        examples = []
        stats = {'up': 0, 'down': 0, 'neutral': 0, 'total': 0}
        
        print(f"Processing {len(trade_sequences)} bars...")
        
        for i in range(len(trade_sequences) - lookahead_bars):
            current_trades = trade_sequences[i]
            future_trades = trade_sequences[i + lookahead_bars]
            
            # Get prediction
            signal = self.predictor.predict(current_trades)
            if signal is None:
                continue
            
            # Calculate actual future return
            current_price = current_trades[-1].price
            future_price = future_trades[-1].price
            future_return = (future_price - current_price) / current_price
            
            # Generate training example
            example = self._create_example(
                signal=signal,
                future_return=future_return,
                bar_index=i
            )
            
            examples.append(example)
            
            # Update stats
            actual = example['metadata']['actual_direction']
            stats[actual.lower()] += 1
            stats['total'] += 1
        
        # Save to file
        self._save_to_file(examples, output_file)
        
        return {
            'examples_generated': len(examples),
            'file_path': output_file,
            'stats': stats,
            'examples': examples[:3]  # Return first 3 for inspection
        }
    
    def _create_example(self,
                       signal: VolumeSignal,
                       future_return: float,
                       bar_index: int) -> Dict:
        """Create single training example"""
        
        features = signal.features
        price = signal.price
        
        # Determine actual direction
        if future_return > 0.001:
            actual_direction = "UP"
        elif future_return < -0.001:
            actual_direction = "DOWN"
        else:
            actual_direction = "NEUTRAL"
        
        # Build natural language context
        nl_context = self._build_context(features)
        
        # Build system prompt
        system_prompt = """You are an expert quantitative trading analyst specializing in market microstructure.
Your task is to analyze order flow, volume profiles, and liquidity conditions to predict short-term price direction.

Analyze the data carefully and provide:
1. Direction prediction (UP, DOWN, or NEUTRAL)
2. Confidence level (0-100%)
3. Key reasoning based on volume/flow metrics
4. Risk management suggestion (stop loss level)

Be precise and base your analysis only on the provided metrics."""
        
        # Build user prompt
        user_prompt = self._build_user_prompt(price, nl_context, features)
        
        # Build assistant response
        pred_str = "UP" if signal.predicted_direction == 1 else \
                   ("DOWN" if signal.predicted_direction == -1 else "NEUTRAL")
        
        assistant_response = self._build_response(
            pred_str, 
            signal.confidence, 
            features, 
            nl_context
        )
        
        return {
            "instruction": system_prompt,
            "input": user_prompt,
            "output": assistant_response,
            "metadata": {
                "bar_index": bar_index,
                "actual_direction": actual_direction,
                "predicted_direction": pred_str,
                "actual_return": future_return,
                "predicted_confidence": signal.confidence,
                "timestamp": features.get('timestamp'),
                "risk_params": {
                    "stop_loss": features.get('stop_loss_price'),
                    "take_profit": features.get('take_profit_price'),
                    "risk_reward": features.get('risk_reward_ratio')
                },
                "raw_features": features
            }
        }
    
    def _build_context(self, features: Dict) -> str:
        """Build natural language description of market conditions"""
        parts = []
        
        # OFI description
        ofi = features.get('ofi_10', 0)
        if abs(ofi) > 0.6:
            parts.append(f"Extreme {'buying' if ofi > 0 else 'selling'} pressure (OFI: {ofi:+.2f})")
        elif abs(ofi) > 0.3:
            parts.append(f"Moderate {'buying' if ofi > 0 else 'selling'} interest (OFI: {ofi:+.2f})")
        else:
            parts.append("Balanced order flow")
        
        # Delta description
        delta = features.get('cumulative_delta', 0)
        if abs(delta) > 50000:
            parts.append(f"Large {'long' if delta > 0 else 'short'} cumulative delta ({abs(delta):,.0f})")
        
        # VWAP description
        vwap_dev = features.get('vwap_deviation', 0) * 100
        if abs(vwap_dev) > 1.0:
            parts.append(f"Price {'above' if vwap_dev > 0 else 'below'} VWAP by {abs(vwap_dev):.2f}%")
        
        # Volume profile
        skew = features.get('profile_skew', 0)
        if skew > 0.5:
            parts.append("Volume concentrated at higher prices (resistance likely)")
        elif skew < -0.5:
            parts.append("Volume concentrated at lower prices (support likely)")
        
        # Liquidity
        spread = features.get('spread_bps', 0)
        if spread > 5:
            parts.append(f"Wide spread ({spread:.1f} bps) - exercise caution")
        
        return "; ".join(parts)
    
    def _build_user_prompt(self, price: float, context: str, features: Dict) -> str:
        """Build structured user prompt"""
        return f"""Current Market State:
Price: ${price:.2f}
Context: {context}

Key Metrics:
├─ Order Flow Imbalance (10-bar): {features.get('ofi_10', 0):+.3f}
├─ Cumulative Delta: {features.get('cumulative_delta', 0):,.0f}
├─ VWAP Deviation: {features.get('vwap_deviation', 0)*100:+.2f}%
├─ Volume Profile Skew: {features.get('profile_skew', 0):+.2f}
├─ Volume Acceleration: {features.get('volume_acceleration', 1.0):.2f}x
├─ Price Velocity: {features.get('price_velocity', 0)*100:+.4f}%
└─ Spread: {features.get('spread_bps', 0):.1f} bps

Risk Levels:
├─ Suggested Stop Loss: ${features.get('stop_loss_price', 0):.2f}
├─ Suggested Take Profit: ${features.get('take_profit_price', 0):.2f}
└─ Risk/Reward Ratio: 1:{features.get('risk_reward_ratio', 0):.1f}

Analyze and predict the direction for the next 5 minutes."""
    
    def _build_response(self, 
                       prediction: str, 
                       confidence: float, 
                       features: Dict,
                       context: str) -> str:
        """Build assistant response with reasoning"""
        
        reasons = []
        
        # Primary reason
        ofi = features.get('ofi_10', 0)
        if abs(ofi) > 0.3:
            reasons.append(f"strong {'buying' if ofi > 0 else 'selling'} pressure in order flow")
        
        # Secondary reason
        delta = features.get('cumulative_delta', 0)
        if abs(delta) > 10000:
            reasons.append(f"cumulative delta favors {'bulls' if delta > 0 else 'bears'}")
        
        # Volume profile reason
        skew = features.get('profile_skew', 0)
        if abs(skew) > 0.3:
            if (skew > 0 and prediction == "UP") or (skew < 0 and prediction == "DOWN"):
                reasons.append("volume profile supports continuation")
            else:
                reasons.append("volume profile suggests mean reversion")
        
        reason_text = ", ".join(reasons) if reasons else "mixed signals"
        
        response = f"""Prediction: {prediction}
Confidence: {confidence*100:.1f}%

Reasoning: {reason_text.capitalize()}. {context.split(';')[0]}.

Risk Management: 
- Stop Loss: ${features.get('stop_loss_price', 0):.2f} ({abs(features.get('stop_loss_price', 0) - features.get('current_price', 0))/features.get('current_price', 1)*100:.1f}%)
- Position Size: {'Reduced' if features.get('spread_bps', 0) > 5 else 'Standard'} due to {'wide spreads' if features.get('spread_bps', 0) > 5 else 'normal liquidity'}"""
        
        return response
    
    def _save_to_file(self, examples: List[Dict], filename: str):
        """Save examples to JSONL file"""
        with open(filename, 'w') as f:
            for ex in examples:
                f.write(json.dumps(ex) + '\n')
        print(f"Saved {len(examples)} examples to {filename}")
