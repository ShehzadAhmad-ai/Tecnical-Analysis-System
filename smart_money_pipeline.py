# smart_money_pipeline.py
"""
Smart Money Confirmation Pipeline
Runs liquidity, orderflow, microstructure, and market maker analysis
Uses order book if available, falls back to OHLCV only
"""
from typing import Dict, Optional, List, Any
from datetime import datetime
import pandas as pd
import numpy as np

from config import Config
from logger import log
from signal_model import Signal, SignalStatus

# Import all smart money modules
from liquidity import LiquidityIntelligence
from orderflow import AdvancedOrderFlow
from microstructure import MicrostructureEngine
from market_maker_model import MarketMakerModel, MarketMakerActivity, SmartMoneyFootprint

class SmartMoneyPipeline:
    """
    Smart Money Confirmation Pipeline
    - Runs all enabled smart money modules
    - Uses order book when available (falls back to OHLCV)
    - Calculates smart_money_score
    - Filters signals below SMART_MONEY_MIN_SCORE
    """
    
    def __init__(self):
        # Initialize all modules
        self.liquidity = LiquidityIntelligence()
        self.orderflow = AdvancedOrderFlow()
        self.microstructure = MicrostructureEngine()
        self.market_maker = MarketMakerModel()
        
        # Load weights from config
        self.weights = Config.SMART_MONEY_WEIGHTS
        
        log.info("Smart Money Pipeline initialized")
        log.info(f"  Liquidity: {Config.ENABLE_LIQUIDITY_ANALYSIS}")
        log.info(f"  Orderflow: {Config.ENABLE_ORDERFLOW_ANALYSIS}")
        log.info(f"  Microstructure: {Config.ENABLE_MICROSTRUCTURE_ANALYSIS}")
        log.info(f"  Market Maker: {Config.ENABLE_MARKET_MAKER_ANALYSIS}")
    
    def confirm(self, signal: Signal, df: pd.DataFrame, order_book: Optional[Dict] = None) -> Optional[Signal]:
        """
        Run smart money confirmation on a signal that passed MTF
        
        Args:
            signal: Signal that passed Phase 2 (MTF)
            df: OHLCV DataFrame
            order_book: Optional order book data (if available)
        
        Returns:
            Updated signal or None if filtered out
        """
        # Only run on signals that passed MTF
        if signal.status != SignalStatus.MTF_PASSED:
            return None
        
        try:
            # Store individual scores
            component_scores = {}
            component_details = {}
            
            # ===== 1. LIQUIDITY ANALYSIS =====
            if Config.ENABLE_LIQUIDITY_ANALYSIS:
                liquidity_score, liquidity_details = self._analyze_liquidity(df)
                component_scores['liquidity'] = liquidity_score
                component_details['liquidity'] = liquidity_details
            
            # ===== 2. ORDERFLOW ANALYSIS =====
            if Config.ENABLE_ORDERFLOW_ANALYSIS:
                orderflow_score, orderflow_details = self._analyze_orderflow(df)
                component_scores['orderflow'] = orderflow_score
                component_details['orderflow'] = orderflow_details
            
            # ===== 3. MICROSTRUCTURE ANALYSIS =====
            if Config.ENABLE_MICROSTRUCTURE_ANALYSIS:
                microstructure_score, microstructure_details = self._analyze_microstructure(df)
                component_scores['microstructure'] = microstructure_score
                component_details['microstructure'] = microstructure_details
            
            # ===== 4. MARKET MAKER ANALYSIS =====
            if Config.ENABLE_MARKET_MAKER_ANALYSIS:
                market_maker_score, market_maker_details = self._analyze_market_maker(df, order_book)
                component_scores['market_maker'] = market_maker_score
                component_details['market_maker'] = market_maker_details
            
            # Calculate weighted smart money score
            smart_money_score = self._calculate_smart_money_score(component_scores)
            
            # Apply smart money filter
            if smart_money_score < Config.SMART_MONEY_MIN_SCORE:
                log.debug(f"{signal.symbol}: Smart money score {smart_money_score:.2f} < {Config.SMART_MONEY_MIN_SCORE}")
                return None
            
            # Update signal with smart money data
            signal.smart_money_score = smart_money_score
            signal.liquidity_sweep = component_details.get('liquidity', {}).get('sweeps')
            signal.orderflow_bias = component_details.get('orderflow', {}).get('bias', 'NEUTRAL')
            signal.status = SignalStatus.SMART_MONEY_PASSED
            
            # Terminal output
            self._print_smart_money_output(signal, component_scores, component_details)
            
            return signal
            
        except Exception as e:
            log.error(f"Error in smart money pipeline for {signal.symbol}: {e}")
            return None  # Fail gracefully, don't crash
    
    def _analyze_liquidity(self, df: pd.DataFrame) -> tuple[float, Dict]:
        """Analyze liquidity patterns"""
        try:
            score = 0.5
            details = {}
            
            # Detect equal highs/lows (resting liquidity)
            equal_levels = self.liquidity.detect_equal_highs_lows(df)
            details['equal_highs'] = len(equal_levels.get('equal_highs', []))
            details['equal_lows'] = len(equal_levels.get('equal_lows', []))
            
            # Stop hunt probability
            stop_hunt = self.liquidity.detect_stop_hunt_probability(df)
            details['stop_hunt_prob'] = stop_hunt.get('probability', 0)
            
            # Detect inducements (false breakouts)
            inducements = self.liquidity.detect_inducement(df)
            details['inducements'] = len(inducements)
            
            # Detect sweep failures
            sweep_failures = self.liquidity.detect_sweep_failure(df)
            details['sweep_failures'] = len(sweep_failures)
            
            # Calculate score based on findings
            if details['stop_hunt_prob'] > 0.6:
                score += 0.15  # Strong liquidity grab
            if details['inducements'] > 0:
                score += 0.1   # False breakout detected
            if details['sweep_failures'] > 0:
                score += 0.1   # Failed sweep (reversal)
            
            # Resting liquidity adds confidence
            if details['equal_highs'] + details['equal_lows'] > 3:
                score += 0.1
            
            return min(0.99, score), details
            
        except Exception as e:
            log.debug(f"Liquidity analysis error: {e}")
            return 0.5, {'error': str(e)}
    
    def _analyze_orderflow(self, df: pd.DataFrame) -> tuple[float, Dict]:
        """Analyze order flow patterns"""
        try:
            # Get consolidated orderflow signal
            of_signal = self.orderflow.generate_orderflow_signal(df)
            
            details = {
                'direction': of_signal.direction,
                'strength': of_signal.strength,
                'cvd_divergence': of_signal.details.get('cvd', {}).get('divergence'),
                'absorption_count': of_signal.details.get('absorption_count', 0),
                'exhaustion_count': of_signal.details.get('exhaustion_count', 0),
                'bid_ask_bias': of_signal.details.get('bid_ask', {}).get('bias')
            }
            
            # Score is the confidence from orderflow signal
            score = 0.5 + of_signal.confidence
            
            # Boost for strong signals
            if of_signal.strength > 0.7:
                score += 0.1
            if details['absorption_count'] > 0:
                score += 0.1  # Absorption indicates smart money
            if details['exhaustion_count'] > 0:
                score += 0.1  # Exhaustion indicates reversal
            
            return min(0.99, score), details
            
        except Exception as e:
            log.debug(f"Orderflow analysis error: {e}")
            return 0.5, {'error': str(e)}
    
    def _analyze_microstructure(self, df: pd.DataFrame) -> tuple[float, Dict]:
        """Analyze market microstructure"""
        try:
            structure = self.microstructure.analyze_structure(df)
            
            details = {
                'bos_count': len(structure.get('bos', [])),
                'choch_count': len(structure.get('choch', [])),
                'fvg_count': len(structure.get('fvg', [])),
                'order_blocks': len(structure.get('order_block', [])),
                'structure_health': structure.get('structure_health', 'UNKNOWN'),
                'composite_confidence': structure.get('composite_confidence', 0.1)
            }
            
            # Score from microstructure confidence
            score = structure.get('composite_confidence', 0.5)
            
            # Boost for clean structure
            if details['structure_health'] == 'CLEAN':
                score += 0.15
            if details['bos_count'] > 0 and details['fvg_count'] > 0:
                score += 0.1  # Multiple confirmations
            
            return min(0.99, score), details
            
        except Exception as e:
            log.debug(f"Microstructure analysis error: {e}")
            return 0.5, {'error': str(e)}
    
    def _analyze_market_maker(self, df: pd.DataFrame, order_book: Optional[Dict]) -> tuple[float, Dict]:
        """Analyze market maker activity - uses order book if available"""
        try:
            details = {}
            
            # Try to use order book if available
            if order_book and Config.ENABLE_MARKET_MAKER_ANALYSIS:
                mm_position = self.market_maker.analyze_market_maker_activity(df, order_book)
                
                details = {
                    'activity_type': mm_position.activity_type.value if mm_position.activity_type else 'NEUTRAL',
                    'net_position': mm_position.net_position,
                    'inventory_imbalance': mm_position.inventory_imbalance,
                    'activity_level': mm_position.activity_level,
                    'confidence': mm_position.confidence,
                    'data_source': 'order_book'
                }
                
                # Score based on market maker positioning
                score = 0.5
                
                # Aggressive positioning = strong signal
                if mm_position.activity_type in [MarketMakerActivity.AGGRESSIVE_BUYING, 
                                                MarketMakerActivity.AGGRESSIVE_SELLING]:
                    score += 0.2 * mm_position.confidence
                elif mm_position.activity_type in [MarketMakerActivity.PASSIVE_BUYING,
                                                  MarketMakerActivity.PASSIVE_SELLING]:
                    score += 0.1 * mm_position.confidence
                
                # Add inventory imbalance impact
                score += abs(mm_position.inventory_imbalance) * 0.2
                
            else:
                # Fallback to OHLCV-only analysis
                log.debug("Order book unavailable, using OHLCV proxy for market maker analysis")
                proxy = self.market_maker.proxy_options_flow(df)
                
                details = {
                    'put_call_ratio': proxy.put_call_ratio,
                    'implied_volatility': proxy.implied_volatility,
                    'dealer_flow': proxy.dealer_hedge_flow,
                    'unusual_activity': proxy.unusual_activity_score,
                    'data_source': 'ohlcv_proxy'
                }
                
                # Score based on proxy data
                score = 0.5
                
                # Unusual activity = smart money
                if proxy.unusual_activity_score > 0.6:
                    score += 0.15
                
                # Dealer flow direction
                if abs(proxy.dealer_hedge_flow) > 0.3:
                    score += 0.1
                
                # Put/call ratio extremes
                if proxy.put_call_ratio < 0.7 or proxy.put_call_ratio > 1.3:
                    score += 0.1
            
            return min(0.99, score), details
            
        except Exception as e:
            log.debug(f"Market maker analysis error: {e}")
            return 0.5, {'error': str(e), 'data_source': 'fallback'}
    
    def _calculate_smart_money_score(self, component_scores: Dict[str, float]) -> float:
        """Calculate weighted smart money score"""
        if not component_scores:
            return 0.5
        
        total_score = 0.0
        total_weight = 0.0
        
        for component, score in component_scores.items():
            weight = self.weights.get(component, 0.25)
            total_score += score * weight
            total_weight += weight
        
        # Normalize by total weight used
        if total_weight > 0:
            final_score = total_score / total_weight
        else:
            final_score = 0.5
        
        return min(0.99, max(0.01, final_score))
    
    def _print_smart_money_output(self, signal: Signal, scores: Dict, details: Dict):
        """Print formatted smart money output"""
        log.info("\n" + "="*60)
        log.info(f"[SMART MONEY] {signal.symbol} {signal.timeframe}")
        log.info(f"Score: {signal.smart_money_score:.2f}")
        log.info(f"Status: {'PASSED' if signal.smart_money_score >= Config.SMART_MONEY_MIN_SCORE else 'FAILED'}")
        
        # Component scores
        log.info("-" * 40)
        if 'liquidity' in scores:
            liq = details.get('liquidity', {})
            log.info(f"Liquidity: {scores['liquidity']:.2f} | Stop Hunts: {liq.get('stop_hunt_prob', 0):.1%} | Inducements: {liq.get('inducements', 0)}")
        
        if 'orderflow' in scores:
            of = details.get('orderflow', {})
            log.info(f"Orderflow: {scores['orderflow']:.2f} | Bias: {of.get('direction', 'NEUTRAL')} | CVD: {of.get('cvd_divergence', 'none')}")
        
        if 'microstructure' in scores:
            ms = details.get('microstructure', {})
            log.info(f"Microstructure: {scores['microstructure']:.2f} | BOS: {ms.get('bos_count', 0)} | FVGs: {ms.get('fvg_count', 0)} | Health: {ms.get('structure_health', 'UNKNOWN')}")
        
        if 'market_maker' in scores:
            mm = details.get('market_maker', {})
            source = mm.get('data_source', 'unknown')
            if source == 'order_book':
                log.info(f"Market Maker: {scores['market_maker']:.2f} | Activity: {mm.get('activity_type', 'NEUTRAL')} | Imbalance: {mm.get('inventory_imbalance', 0):.2f}")
            else:
                log.info(f"Market Maker: {scores['market_maker']:.2f} | Proxy: P/C {mm.get('put_call_ratio', 1.0):.2f} | Unusual: {mm.get('unusual_activity', 0):.2f}")
        
        log.info("="*60)