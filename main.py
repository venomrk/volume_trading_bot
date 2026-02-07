#!/usr/bin/env python3
"""
Volume-Based Trading Algorithm
Main execution script
"""

import argparse
import yaml
import json
import numpy as np
from pathlib import Path
from typing import Dict

# Import modules
from src.data_structures import Trade
from src.predictor import VolumeImbalancePredictor
from src.training_generator import LLMTrainingGenerator
from src.utils import DataLoader


def load_config(config_path: str = "config.yaml") -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_training_mode(config: Dict, data_path: str = None):
    """Generate training data from trade history"""
    print("=" * 60)
    print("MODE: Training Data Generation")
    print("=" * 60)
    
    # Initialize predictor
    pred_config = config['prediction']
    predictor = VolumeImbalancePredictor(
        prediction_horizon=pred_config['horizon'],
        confidence_threshold=pred_config['confidence_threshold'],
        stop_loss_pct=pred_config['stop_loss_pct'],
        take_profit_pct=pred_config['take_profit_pct']
    )
    
    # Load data
    if data_path:
        print(f"\nLoading data from: {data_path}")
        bars = DataLoader.from_csv(data_path, bar_interval=config['data']['bar_interval'])
    else:
        print("\nGenerating synthetic data...")
        bars = DataLoader.generate_synthetic(n_bars=500)
    
    print(f"Loaded {len(bars)} bars")
    
    # Generate training data
    generator = LLMTrainingGenerator(predictor)
    result = generator.generate_dataset(
        trade_sequences=bars,
        lookahead_bars=pred_config['horizon'],
        output_file=config['output']['training_file']
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("GENERATION SUMMARY")
    print("=" * 60)
    print(f"Examples generated: {result['examples_generated']}")
    print(f"Distribution: {result['stats']}")
    print(f"Output file: {result['file_path']}")
    
    # Show sample
    print("\nSample example:")
    print(json.dumps(result['examples'][0], indent=2)[:1000])
    
    return result


def run_backtest_mode(config: Dict, data_path: str):
    """Run backtest on historical data"""
    print("=" * 60)
    print("MODE: Backtest")
    print("=" * 60)
    
    predictor = VolumeImbalancePredictor(
        prediction_horizon=config['prediction']['horizon'],
        confidence_threshold=config['prediction']['confidence_threshold']
    )
    
    bars = DataLoader.from_csv(data_path)
    print(f"Loaded {len(bars)} bars")
    
    signals = []
    returns = []
    
    for i in range(len(bars) - config['prediction']['horizon']):
        signal = predictor.predict(bars[i])
        if signal and signal.predicted_direction != 0:
            future_price = bars[i + config['prediction']['horizon']][-1].price
            current_price = signal.price
            
            trade_return = (future_price - current_price) / current_price
            directional_return = trade_return * signal.predicted_direction
            
            signals.append(signal)
            returns.append(directional_return)
    
    # Calculate metrics
    returns = np.array(returns)
    win_rate = np.mean(returns > 0)
    avg_return = np.mean(returns)
    sharpe = np.mean(returns) / np.std(returns) if len(returns) > 0 else 0
    
    print(f"\nSignals generated: {len(signals)}")
    print(f"Win rate: {win_rate*100:.1f}%")
    print(f"Average return: {avg_return*100:.4f}%")
    print(f"Sharpe ratio: {sharpe:.2f}")
    print(f"Total return: {(np.prod(1 + returns) - 1)*100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Volume Trading Bot")
    parser.add_argument('--mode', choices=['train', 'backtest'], 
                       default='train', help='Operation mode')
    parser.add_argument('--data', type=str, help='Path to trade data CSV')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Create output directory
    Path(config['output']['training_file']).parent.mkdir(parents=True, exist_ok=True)
    
    # Execute mode
    if args.mode == 'train':
        run_training_mode(config, args.data)
    elif args.mode == 'backtest':
        if not args.data:
            raise ValueError("Backtest mode requires --data argument")
        run_backtest_mode(config, args.data)


if __name__ == "__main__":
    main()
