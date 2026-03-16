# timing_pipeline.py
"""
Timing Prediction Pipeline (Phase 7)
Predicts expected time to entry and take profit
"""
from typing import Dict, Optional, List, Any
from datetime import datetime
import pandas as pd

from config import Config
from logger import log
from signal_model import Signal, SignalStatus
from entry_timing_predictor import EntryTimingPredictor, TimingPrediction

class TimingPipeline:
    """
    Timing Prediction Pipeline
    - Predicts candles/minutes until entry
    - Predicts time to take profit
    - Updates signal with timing data
    """
    
    def __init__(self):
        self.predictor = EntryTimingPredictor()
        log.info("Timing Pipeline initialized")
    
    def process_signal(self, signal: Signal, df: pd.DataFrame) -> Optional[Signal]:
        """
        Process a signal through timing prediction
        
        Args:
            signal: Signal that passed Phase 6 (Risk)
            df: OHLCV DataFrame
        
        Returns:
            Updated signal with timing predictions
        """
        # Only run on signals that passed Risk
        if signal.status != SignalStatus.RISK_PASSED:
            return None
        
        try:
            # Convert signal to dict for predictor
            signal_dict = {
                'direction': signal.direction,
                'entry_zone_low': signal.entry_zone_low,
                'entry_zone_high': signal.entry_zone_high,
                'take_profit': signal.take_profit
            }
            
            # Get timing prediction
            prediction = self.predictor.predict_entry_timing(df, signal_dict)
            
            # Update signal with timing data
            signal.expected_candles_to_entry = prediction.expected_candles_to_entry
            signal.expected_minutes_to_entry = prediction.expected_minutes_to_entry
            signal.expected_time_to_tp = prediction.expected_minutes_to_tp

            # ADD THIS LINE - set status to TIMING_PASSED
            signal.status = SignalStatus.TIMING_PASSED
    
            
            # Add timing reasons to confirmation reasons
            if prediction.reasons:
                signal.confirmation_reasons.extend(prediction.reasons[:3])
            
            # Terminal output
            self._print_timing_output(signal, prediction)
            
            return signal
            
        except Exception as e:
            log.error(f"Error in timing pipeline for {signal.symbol}: {e}")
            return signal  # Return original signal on error
    
    def _print_timing_output(self, signal: Signal, prediction: TimingPrediction):
        """Print formatted timing output"""
        log.info("\n" + "="*60)
        log.info(f"[TIMING] {signal.symbol} {signal.timeframe}")
        log.info("-" * 40)
        log.info(f"ENTRY TIMING:")
        log.info(f"  Expected: {prediction.expected_candles_to_entry} candles | {prediction.expected_minutes_to_entry} minutes")
        log.info(f"  Confidence: {prediction.entry_confidence:.1%} ({prediction.entry_confidence_level.value})")
        log.info(f"  Estimated: {prediction.estimated_entry_time.strftime('%H:%M:%S') if prediction.estimated_entry_time else 'N/A'}")
        log.info("-" * 40)
        log.info(f"TAKE PROFIT TIMING:")
        log.info(f"  Expected: {prediction.expected_candles_to_tp} candles | {prediction.expected_minutes_to_tp} minutes")
        log.info(f"  Confidence: {prediction.tp_confidence:.1%} ({prediction.tp_confidence_level.value})")
        log.info(f"  Estimated: {prediction.estimated_tp_time.strftime('%H:%M:%S') if prediction.estimated_tp_time else 'N/A'}")
        log.info("-" * 40)
        log.info(f"Market Conditions:")
        log.info(f"  Avg Candle Speed: {prediction.avg_candle_speed}% of price")
        log.info(f"  Volatility: {prediction.volatility_regime}")
        log.info(f"  Momentum: {prediction.momentum_score:+.2f}")
        log.info(f"  Congestion: {prediction.congestion_level:.1%}")
        if prediction.acceleration_factor != 0:
            log.info(f"  Acceleration: {prediction.acceleration_factor:+.4f}")
        log.info("-" * 40)
        if prediction.reasons:
            log.info("Reasons:")
            for reason in prediction.reasons[:3]:
                log.info(f"  • {reason}")
        log.info("="*60)