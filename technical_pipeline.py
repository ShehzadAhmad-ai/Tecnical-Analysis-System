# technical_pipeline.py
"""
Technical Analysis Pipeline
Runs all technical modules in correct order and produces unified technical signal
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from config import Config
from logger import log
from signal_model import Signal, SignalStatus

# Import all technical modules
from market_structure import detect_swings
from price_location import detect_support_resistance, vwap_position
from price_action import detect_candlestick_patterns
from enhanced_patterns import EnhancedPatternDetector
from dynamic_indicators import DynamicIndicatorConfig
from strategies import StrategyManager
from technical_analyzer import TechnicalAnalyzer

class TechnicalPipeline:
    """
    Orchestrates all technical analysis modules in correct order:
    1. Structure foundation (market_structure, price_location)
    2. Indicator intelligence (dynamic_indicators, technical_analyzer)
    3. Pattern intelligence (enhanced_patterns, price_action)
    4. Strategy execution (strategies)
    5. Technical scoring & filtering
    """
    
    def __init__(self):
        self.pattern_detector = EnhancedPatternDetector()
        self.dynamic_indicators = DynamicIndicatorConfig()
        self.strategy_manager = StrategyManager()
        self.tech_analyzer = TechnicalAnalyzer()
        
        # Cache for asset profiles
        self.asset_profiles = {}
        
        log.info("Technical Pipeline initialized")
    
    def analyze(self, df: pd.DataFrame, symbol: str, timeframe: str, 
                market_regime: Dict) -> Optional[Dict]:
        """
        Run complete technical analysis pipeline
        
        Args:
            df: OHLCV DataFrame
            symbol: Trading pair
            timeframe: Timeframe
            market_regime: Market regime from market_regime.py
        
        Returns:
            Technical analysis result dict or None if fails
        """
        if df is None or df.empty or len(df) < Config.MIN_CANDLES_REQUIRED:
            return None
        
        try:
            # STEP 1: Calculate all indicators (technical_analyzer.py)
            df = self.tech_analyzer.calculate_all_indicators(df, symbol)
            
            # STEP 2: Get dynamic indicator settings for this asset
            if symbol not in self.asset_profiles:
                profile = self.dynamic_indicators.analyze_asset(symbol, df)
                self.asset_profiles[symbol] = profile
            settings = self.dynamic_indicators.get_indicator_settings(symbol)
            
            # STEP 3: Market Structure Analysis (market_structure.py)
            structure_data = detect_swings(df)
            
            # STEP 4: Price Location Analysis (price_location.py)
            sr_data = detect_support_resistance(df)
            vwap_data = vwap_position(df)
            
            # STEP 5: Pattern Detection (enhanced_patterns.py, price_action.py)
            patterns_list = self.pattern_detector.detect_all_patterns(df)
            candlestick_patterns = detect_candlestick_patterns(df)
            
            # Convert patterns to dict format for strategies
            patterns_dict = {}
            for p in patterns_list:
                patterns_dict[p.name] = p.reliability * p.context_score
            for cp in candlestick_patterns:
                patterns_dict[cp['name']] = cp['confidence']
            
            # STEP 6: Prepare indicators dict for strategies
            current_price = float(df['close'].iloc[-1])
            indicators = {
                'price': current_price,
                'ema_fast': float(df['ema_8'].iloc[-1]) if 'ema_8' in df else 0,
                'ema_medium': float(df['ema_21'].iloc[-1]) if 'ema_21' in df else 0,
                'ema_slow': float(df['ema_50'].iloc[-1]) if 'ema_50' in df else 0,
                'rsi': float(df['rsi'].iloc[-1]) if 'rsi' in df else 50,
                'macd_histogram': float(df['macd_hist'].iloc[-1]) if 'macd_hist' in df else 0,
                'bb_position': self._calculate_bb_position(df),
                'bb_width': float(df['bb_width'].iloc[-1]) if 'bb_width' in df else 0,
                'volume_ratio': float(df['volume_ratio'].iloc[-1]) if 'volume_ratio' in df else 1,
                'atr': float(df['atr'].iloc[-1]) if 'atr' in df else current_price * 0.02,
                'supports': sr_data.get('supports', []),
                'resistances': sr_data.get('resistances', []),
                'vwap': vwap_data.get('vwap'),
                'vwap_position': vwap_data.get('position', 'NEUTRAL'),
                'premium_discount': sr_data.get('premium_discount_zones', {})
            }
            
            # STEP 7: Prepare smart money dict for strategies
            smart_money = {
                'context': structure_data.get('institutional_bias', {}),
                'order_blocks': structure_data.get('order_blocks', []),
                'fair_value_gaps': [],  # Would come from microstructure.py
                'market_structure': {
                    'bos': structure_data.get('bos', []),
                    'choch': structure_data.get('choch', []),
                    'trend': structure_data.get('market_structure', 'NEUTRAL')
                }
            }
            
            # STEP 8: Run all strategies
            strategy_signals = self.strategy_manager.analyze(df, indicators, patterns_dict, smart_money)
            combined = self.strategy_manager.combine_signals(strategy_signals)
            if not strategy_signals:
                log.debug(f"{symbol}: No strategy signals generated")
                return None
            
            # STEP 9: Combine signals
            combined = self.strategy_manager.combine_signals(strategy_signals)
            
            if combined['action'] == 'HOLD':
                return None
            
            # STEP 10: Calculate technical score
            technical_score = self._calculate_technical_score(
                combined, structure_data, indicators, patterns_dict, market_regime
            )
            
            # STEP 11: Apply technical filter
            if technical_score < Config.TECHNICAL_MIN_SCORE:
                log.debug(f"{symbol}: Technical score {technical_score:.2f} < {Config.TECHNICAL_MIN_SCORE}")
                return None
            
            # STEP 12: Calculate dynamic stops (will be refined in risk stage)
            stops = self._calculate_preliminary_stops(
                df, combined['action'], current_price, structure_data, indicators
            )
            
            # STEP 13: Prepare technical output
            result = {
                'symbol': symbol,
                'timeframe': timeframe,
                'direction': combined['action'],
                'technical_score': technical_score,
                'technical_reasons': combined.get('reasons', []),
                'strategy_confirmed': combined.get('strategies_used', []),
                'entry_price': current_price,
                'stop_loss': stops['stop_loss'],
                'take_profit': stops['take_profit'],
                'entry_zone_low': stops['entry_zone_low'],
                'entry_zone_high': stops['entry_zone_high'],
                'risk_reward_ratio': stops['risk_reward'],
                'volatility_state': self._get_volatility_state(indicators),
                'market_regime': market_regime.get('regime', 'UNKNOWN'),
                'structure_data': structure_data,
                'sr_data': sr_data,
                'indicators': indicators,
                'patterns': patterns_dict,
                'strategy_details': combined.get('strategy_details', [])
            }
            
            # Terminal output
            self._print_technical_output(result)
            
            return result
            
        except Exception as e:
            log.error(f"Error in technical pipeline for {symbol}: {e}")
            return None
    
    def _calculate_bb_position(self, df: pd.DataFrame) -> float:
        """Calculate Bollinger Band position (0-1)"""
        try:
            if 'bb_upper' in df and 'bb_lower' in df and 'bb_middle' in df:
                price = df['close'].iloc[-1]
                upper = df['bb_upper'].iloc[-1]
                lower = df['bb_lower'].iloc[-1]
                
                if upper > lower:
                    return (price - lower) / (upper - lower)
            return 0.5
        except:
            return 0.5
    
    def _calculate_technical_score(self, combined: Dict, structure: Dict, 
                                   indicators: Dict, patterns: Dict, 
                                   market_regime: Dict) -> float:
        """
        Calculate comprehensive technical score (0-1)
        Combines strategy confidence, structure quality, and market conditions
        """
        score = combined.get('confidence', 0.5)
        
        # Boost from structure
        if structure.get('institutional_bias', {}).get('confidence', 0) > 0.7:
            score += 0.1
        
        # Boost from strong patterns
        if patterns and max(patterns.values()) > 0.8:
            score += 0.1
        
        # Boost from volume
        if indicators.get('volume_ratio', 1) > 1.5:
            score += 0.05
        
        # Adjust for market regime
        if market_regime.get('type') == 'TREND' and combined['action'] in ['BUY', 'SELL']:
            score += 0.05
        elif market_regime.get('type') == 'RANGE' and 'mean_reversion' in str(combined.get('strategies_used')):
            score += 0.05
        
        return min(0.99, max(0.01, score))
    
    def _calculate_preliminary_stops(self, df: pd.DataFrame, direction: str, 
                                     entry: float, structure: Dict, 
                                     indicators: Dict) -> Dict:
        """
        Calculate preliminary stops (will be refined in risk stage)
        """
        atr = indicators.get('atr', entry * 0.02)
        
        # Get structure levels
        supports = structure.get('order_blocks', []) + indicators.get('supports', [])
        resistances = structure.get('order_blocks', []) + indicators.get('resistances', [])
        
        if direction == 'BUY':
            # Find nearest support below
            candidates = [s for s in supports if isinstance(s, (int, float)) and s < entry]
            if candidates:
                stop = max(candidates) * 0.995
                entry_zone_low = stop * 1.002
                entry_zone_high = entry
            else:
                stop = entry - (atr * 1.5)
                entry_zone_low = stop * 1.01
                entry_zone_high = entry
            
            tp = entry + (atr * 3.0)
            
        else:  # SELL
            # Find nearest resistance above
            candidates = [r for r in resistances if isinstance(r, (int, float)) and r > entry]
            if candidates:
                stop = min(candidates) * 1.005
                entry_zone_low = entry
                entry_zone_high = stop * 0.998
            else:
                stop = entry + (atr * 1.5)
                entry_zone_low = entry
                entry_zone_high = stop * 0.99
            
            tp = entry - (atr * 3.0)
        
        risk = abs(entry - stop)
        reward = abs(tp - entry)
        rr = reward / risk if risk > 0 else 0
        
        return {
            'stop_loss': round(stop, 6),
            'take_profit': round(tp, 6),
            'entry_zone_low': round(entry_zone_low, 6),
            'entry_zone_high': round(entry_zone_high, 6),
            'risk_reward': round(rr, 2)
        }
    
    def _get_volatility_state(self, indicators: Dict) -> str:
        """Determine volatility state from ATR"""
        atr_pct = indicators.get('atr', 0) / indicators.get('price', 1)
        
        if atr_pct < 0.005:
            return 'LOW'
        elif atr_pct < 0.02:
            return 'NORMAL'
        elif atr_pct < 0.04:
            return 'HIGH'
        else:
            return 'EXTREME'
    
    def _print_technical_output(self, result: Dict):
        """Print formatted technical output"""
        log.info("\n" + "="*60)
        log.info(f"[TECHNICAL] {result['symbol']} {result['timeframe']}")
        log.info(f"Score: {result['technical_score']:.2f}")
        log.info(f"Status: {'PASSED' if result['technical_score'] >= Config.TECHNICAL_MIN_SCORE else 'FAILED'}")
        log.info(f"Direction: {result['direction']}")
        log.info(f"Entry: {result['entry_price']:.6f}")
        log.info(f"Zone: {result['entry_zone_low']:.6f} - {result['entry_zone_high']:.6f}")
        log.info(f"SL: {result['stop_loss']:.6f} | TP: {result['take_profit']:.6f} | RR: {result['risk_reward_ratio']}")
        log.info(f"Volatility: {result['volatility_state']}")
        log.info("Reasons:")
        for reason in result['technical_reasons'][:5]:
            log.info(f"  - {reason}")
        log.info("="*60)