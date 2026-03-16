# mtf_pipeline.py (FIXED)
"""
Multi-Timeframe Confirmation Pipeline
Runs MTF analysis on technical signals
"""
from typing import Dict, Optional, List
from datetime import datetime
import pandas as pd

from config import Config
from logger import log
from signal_model import Signal, SignalStatus
from multi_timeframe import MultiTimeframeAligner, MTFMetrics
from high_timeframe_confirmer import HighTimeframeConfirmer

class MTFPipeline:
    """
    Multi-Timeframe Confirmation Pipeline
    - Checks higher timeframe alignment
    - Calculates MTF score
    - Filters signals below MTF_MIN_SCORE
    """
    
    def __init__(self, data_fetcher):
        self.mtf_aligner = MultiTimeframeAligner(data_fetcher)
        self.htf_confirmer = HighTimeframeConfirmer(data_fetcher)
        log.info("MTF Pipeline initialized")
    
    def confirm(self, signal: Signal, df: pd.DataFrame) -> Optional[Signal]:
        """
        Run MTF confirmation on a technical signal
        Returns updated signal or None if filtered out
        """
        if signal.status != SignalStatus.TECHNICAL_PASSED:
            return None
        
        try:
            # Get MTF analysis - returns MTFMetrics OBJECT
            mtf_result = self.mtf_aligner.get_comprehensive_mtf_analysis(
                signal.symbol, signal.timeframe
            )
            
            # Get HTF trend structure - returns DICT
            htf_trend = self.htf_confirmer.get_htf_trend_structure(
                signal.symbol, signal.timeframe
            )
            
            # Calculate MTF score
            mtf_score = self._calculate_mtf_score(mtf_result, htf_trend, signal.direction)
            
            # Apply MTF filter
            if mtf_score < Config.MTF_MIN_SCORE:
                log.debug(f"{signal.symbol}: MTF score {mtf_score:.2f} < {Config.MTF_MIN_SCORE}")
                return None
            
            # Update signal
            signal.mtf_score = mtf_score
            signal.htf_trend = htf_trend.get('trend', 'NEUTRAL')
            signal.trend_alignment = self._get_trend_alignment(signal.direction, htf_trend)
            signal.status = SignalStatus.MTF_PASSED
            
            # Terminal output
            self._print_mtf_output(signal, mtf_result)
            
            return signal
            
        except Exception as e:
            log.error(f"Error in MTF pipeline for {signal.symbol}: {e}")
            return None
    
    def _calculate_mtf_score(self, mtf_result, htf_trend: Dict, direction: str) -> float:
        """Calculate MTF confirmation score (0-1)"""
        score = 0.5
        
        # Handle both object and dict for mtf_result
        if isinstance(mtf_result, dict):
            # If it's a dictionary
            stacking_score = mtf_result.get('stacking_score', 0.5)
            hierarchy_score = mtf_result.get('hierarchy_score', 0.5)
            divergence_score = mtf_result.get('divergence_score', 0)
        else:
            # If it's an MTFMetrics object
            stacking_score = getattr(mtf_result, 'stacking_score', 0.5)
            hierarchy_score = getattr(mtf_result, 'hierarchy_score', 0.5)
            divergence_score = getattr(mtf_result, 'divergence_score', 0)
        
        # Add stacking score
        score += stacking_score * 0.2
        
        # Add hierarchy score
        score += hierarchy_score * 0.2
        
        # Add divergence impact (positive for bullish, negative for bearish)
        if direction == 'BUY' and divergence_score > 0:
            score += divergence_score * 0.1
        elif direction == 'SELL' and divergence_score < 0:
            score += abs(divergence_score) * 0.1
        
        # Add trend alignment
        htf_trend_str = htf_trend.get('trend', 'NEUTRAL')
        if direction == 'BUY' and htf_trend_str in ['BULL', 'STRONG_BULL']:
            score += 0.2
        elif direction == 'SELL' and htf_trend_str in ['BEAR', 'STRONG_BEAR']:
            score += 0.2
        
        # Add confidence boost from HTF
        score += htf_trend.get('confidence_boost', 0)
        
        return min(0.99, max(0.01, score))
    
    def _get_trend_alignment(self, direction: str, htf_trend: Dict) -> str:
        """Get trend alignment description"""
        htf_direction = htf_trend.get('trend', 'NEUTRAL')
        
        if direction == 'BUY' and htf_direction in ['BULL', 'STRONG_BULL']:
            return 'ALIGNED_BULLISH'
        elif direction == 'SELL' and htf_direction in ['BEAR', 'STRONG_BEAR']:
            return 'ALIGNED_BEARISH'
        elif direction == 'BUY' and htf_direction in ['BEAR', 'STRONG_BEAR']:
            return 'CONFLICT_BEARISH'
        elif direction == 'SELL' and htf_direction in ['BULL', 'STRONG_BULL']:
            return 'CONFLICT_BULLISH'
        else:
            return 'NEUTRAL'
    
    def _print_mtf_output(self, signal: Signal, mtf_result):
        """Print formatted MTF output"""
        # Extract values from mtf_result (could be object or dict)
        if isinstance(mtf_result, dict):
            stacking = mtf_result.get('stacking_score', 0)
            hierarchy = mtf_result.get('hierarchy_score', 0)
            bias = mtf_result.get('bias', 'NEUTRAL')
            if hasattr(bias, 'value'):
                bias = bias.value
        else:
            stacking = getattr(mtf_result, 'stacking_score', 0)
            hierarchy = getattr(mtf_result, 'hierarchy_score', 0)
            bias = getattr(mtf_result, 'bias', 'NEUTRAL')
            if hasattr(bias, 'value'):
                bias = bias.value
        
        log.info("\n" + "="*60)
        log.info(f"[MTF] {signal.symbol} {signal.timeframe}")
        log.info(f"Score: {signal.mtf_score:.2f}")
        log.info(f"Status: {'PASSED' if signal.mtf_score >= Config.MTF_MIN_SCORE else 'FAILED'}")
        log.info(f"MTF Bias: {bias}")
        log.info(f"HTF Trend: {signal.htf_trend}")
        log.info(f"Alignment: {signal.trend_alignment}")
        log.info(f"Stacking: {stacking:.2f}")
        log.info(f"Hierarchy: {hierarchy:.2f}")
        log.info("="*60)