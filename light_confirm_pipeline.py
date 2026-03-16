# light_confirm_pipeline.py
"""
Light Confirmations Pipeline (Phase 5)
Runs low-weight confirmations on signals that passed Phase 4
"""
from typing import Dict, Optional, List, Any
from datetime import datetime
import pandas as pd
import numpy as np

from config import Config
from logger import log
from signal_model import Signal, SignalStatus
from phase5_data_fetcher import Phase5DataFetcher
from cross_asset_engine import CrossAssetEngine
from funding_oi_engine import FundingOIAnalyzer
from sentiment import Sentiment
from correlation_analyzer import CorrelationAnalyzer
from volume_analyzer import VolumeAnalyzer

class LightConfirmPipeline:
    """
    Light Confirmations Pipeline (Phase 5)
    - Runs low-weight confirmations (cross-asset, funding/OI, sentiment)
    - Enhanced with correlation and volume analysis
    - Applies to signals that passed Phase 4 (Smart Money)
    - Low weights as per plan (0.15 each)
    """
    
    def __init__(self):
        # Initialize dedicated data fetcher for Phase 5
        self.data_fetcher = Phase5DataFetcher()
        
        # Initialize all modules
        self.cross_asset = CrossAssetEngine()
        self.funding_oi = FundingOIAnalyzer()
        self.sentiment = Sentiment()
        self.correlation = CorrelationAnalyzer()
        self.volume = VolumeAnalyzer()
        
        # Load weights from config
        self.weights = Config.LIGHT_CONFIRM_WEIGHTS
        
        log.info("Light Confirm Pipeline initialized")
        log.info(f"  Cross Asset: {Config.ENABLE_CROSS_ASSET}")
        log.info(f"  Funding/OI: {Config.ENABLE_FUNDING_OI}")
        log.info(f"  Sentiment: {Config.ENABLE_SENTIMENT}")
        log.info(f"  Correlation: {Config.ENABLE_CORRELATION}")
        log.info(f"  Volume: {Config.ENABLE_VOLUME_ANALYSIS}")
    
    def confirm(self, signal: Signal, df: pd.DataFrame) -> Optional[Signal]:
        """
        Run light confirmations on a signal that passed Phase 4
        
        Args:
            signal: Signal that passed Phase 4 (Smart Money)
            df: OHLCV DataFrame for the symbol
        
        Returns:
            Updated signal or None if filtered out
        """
        # Only run on signals that passed Smart Money
        if signal.status != SignalStatus.SMART_MONEY_PASSED:
            return None
        
        try:
            # Store component scores
            component_scores = {}
            component_details = {}
            
            current_price = float(df['close'].iloc[-1])
            
            # ===== 1. CROSS-ASSET ANALYSIS =====
            if Config.ENABLE_CROSS_ASSET:
                ca_score, ca_details = self._analyze_cross_asset(signal.symbol, current_price)
                component_scores['cross_asset'] = ca_score
                component_details['cross_asset'] = ca_details
            
            # ===== 2. FUNDING & OPEN INTEREST ANALYSIS =====
            if Config.ENABLE_FUNDING_OI:
                fOi_score, fOi_details = self._analyze_funding_oi(signal.symbol, current_price)
                component_scores['funding_oi'] = fOi_score
                component_details['funding_oi'] = fOi_details
            
            # ===== 3. SENTIMENT ANALYSIS =====
            if Config.ENABLE_SENTIMENT:
                sentiment_score, sentiment_details = self._analyze_sentiment(signal.symbol)
                component_scores['sentiment'] = sentiment_score
                component_details['sentiment'] = sentiment_details
            
            # ===== 4. ENHANCED: CORRELATION ANALYSIS =====
            if Config.ENABLE_CORRELATION:
                corr_score, corr_details = self._analyze_correlation(signal.symbol, df)
                component_scores['correlation'] = corr_score
                component_details['correlation'] = corr_details
            
            # ===== 5. ENHANCED: VOLUME ANALYSIS =====
            if Config.ENABLE_VOLUME_ANALYSIS:
                vol_score, vol_details = self._analyze_volume(df)
                component_scores['volume'] = vol_score
                component_details['volume'] = vol_details
            
            # Calculate weighted light confirm score
            light_confirm_score = self._calculate_light_confirm_score(component_scores)
            
            # Apply light confirm filter (low threshold - just for information)
            if light_confirm_score < Config.LIGHT_CONFIRM_MIN_SCORE:
                log.debug(f"{signal.symbol}: Light confirm score {light_confirm_score:.2f} < {Config.LIGHT_CONFIRM_MIN_SCORE}")
                # Don't reject - just warn (light confirmations are low weight)
                signal.warning_flags.append(f"Low light confirm: {light_confirm_score:.2f}")
            
            # Update signal with light confirm data
            signal.cross_asset_score = component_scores.get('cross_asset', 0.0)
            signal.funding_oi_score = component_scores.get('funding_oi', 0.0)
            signal.sentiment_score = component_scores.get('sentiment', 0.0)
            
            # Add confirmation reasons
            for module, details in component_details.items():
                if 'reasons' in details:
                    signal.confirmation_reasons.extend(details['reasons'][:2])
            
            signal.status = SignalStatus.LIGHT_CONFIRM_PASSED
            signal.final_score = (signal.technical_score * 0.4 + 
                                 signal.mtf_score * 0.3 + 
                                 signal.smart_money_score * 0.2 +
                                 light_confirm_score * 0.1)
            
            # Terminal output
            self._print_light_confirm_output(signal, component_scores, component_details)
            
            return signal
            
        except Exception as e:
            log.error(f"Error in light confirm pipeline for {signal.symbol}: {e}")
            return signal  # Don't reject on error, just return original
    
    def _analyze_cross_asset(self, symbol: str, current_price: float) -> tuple[float, Dict]:
        """Analyze cross-asset correlations"""
        try:
            # Fetch data for major assets
            major_symbols = ['BTC/USDT', 'ETH/USDT']
            price_data = {}
            
            for sym in major_symbols + [symbol]:
                df = self.data_fetcher.fetch_ohlcv(sym, timeframe='1h', limit=100)
                if not df.empty:
                    price_data[sym] = df['close']
            
            if len(price_data) < 2:
                return 0.5, {'reasons': ['Insufficient data']}
            
            # Calculate correlation matrix
            corr_matrix = self.cross_asset.calculate_correlation_matrix(price_data, window=50)
            
            # Get signal for our symbol
            signal_result = self.cross_asset.generate_cross_asset_signal(
                symbol, corr_matrix, {}, price_data.get(symbol, pd.Series())
            )
            
            return signal_result.confidence, {
                'direction': signal_result.direction,
                'drivers': signal_result.drivers,
                'reasons': signal_result.drivers
            }
            
        except Exception as e:
            log.debug(f"Cross-asset analysis error: {e}")
            return 0.5, {'reasons': ['Error in analysis']}
    
    def _analyze_funding_oi(self, symbol: str, current_price: float) -> tuple[float, Dict]:
        """Analyze funding rates and open interest"""
        try:
            # Fetch funding data
            funding_data = {
                'current_rate': self.data_fetcher.fetch_funding_rate(symbol).get('current_rate', 0),
                'history_8h': self.data_fetcher.fetch_funding_rate_history(symbol, limit=8),
                'history_24h': self.data_fetcher.fetch_funding_rate_history(symbol, limit=24),
                'price_change_24h': 0  # Would need price data
            }
            
            # Fetch OI data
            oi = self.data_fetcher.fetch_open_interest(symbol)
            oi_data = {
                'current_oi': oi.get('open_interest', 0),
                'oi_1h_ago': oi.get('open_interest', 0),  # Simplified
                'oi_24h_ago': 0,
                'volume_24h': 0,
                'concentration': 0.5,
                'long_short_ratio': self.data_fetcher.fetch_long_short_ratio(symbol).get('ratio', 1.0)
            }
            
            # Analyze
            funding_metrics = self.funding_oi.analyze_funding_rates(funding_data)
            oi_metrics = self.funding_oi.analyze_open_interest(oi_data)
            
            # Generate signal
            signal_result = self.funding_oi.generate_oi_funding_signal(
                funding_metrics, oi_metrics, current_price
            )
            
            return signal_result.confidence, {
                'direction': signal_result.direction,
                'funding_bias': signal_result.funding_bias.value if signal_result.funding_bias else 'NEUTRAL',
                'oi_trend': signal_result.oi_trend.value if signal_result.oi_trend else 'FLAT',
                'reasons': signal_result.reasons
            }
            
        except Exception as e:
            log.debug(f"Funding/OI analysis error: {e}")
            return 0.5, {'reasons': ['Error in analysis']}
    
    def _analyze_sentiment(self, symbol: str) -> tuple[float, Dict]:
        """Analyze market sentiment"""
        try:
            # Get combined sentiment
            sentiment_data = self.sentiment.get_combined_sentiment(symbol)
            
            # Get fear & greed
            fng = self.sentiment.get_fear_greed_index()
            
            # Calculate score
            score = sentiment_data.get('composite_score', 0.5)
            
            # Adjust based on fear & greed
            if fng['value'] > 70:
                score += 0.1  # Extreme greed - caution
            elif fng['value'] < 30:
                score += 0.1  # Extreme fear - opportunity
            
            return min(0.99, score), {
                'sentiment': sentiment_data.get('signal', 'NEUTRAL'),
                'fear_greed': fng['value'],
                'fear_greed_class': fng['classification'],
                'sources': sentiment_data.get('sources', []),
                'reasons': [f"Fear & Greed: {fng['value']} - {fng['classification']}"]
            }
            
        except Exception as e:
            log.debug(f"Sentiment analysis error: {e}")
            return 0.5, {'reasons': ['Error in analysis']}
    
    def _analyze_correlation(self, symbol: str, df: pd.DataFrame) -> tuple[float, Dict]:
        """Enhanced correlation analysis with BTC dominance"""
        try:
            # Fetch BTC data
            btc_df = self.data_fetcher.fetch_ohlcv('BTC/USDT', timeframe='1h', limit=100)
            
            if btc_df.empty:
                return 0.5, {'reasons': ['No BTC data']}
            
            # BTC dominance analysis
            btc_dominance = self.correlation.analyze_btc_dominance(btc_df['close'])
            
            # Correlation with BTC
            btc_correlation = self.correlation.analyze_correlation_with_btc(
                symbol, btc_df['close'], df['close']
            )
            
            # Fetch data for sector rotation (simplified - use major symbols)
            price_data = {}
            for sym in ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'ADA/USDT']:
                temp_df = self.data_fetcher.fetch_ohlcv(sym, timeframe='1h', limit=50)
                if not temp_df.empty:
                    price_data[sym] = temp_df['close']
            
            # Sector rotation analysis
            sector_rotation = self.correlation.analyze_sector_rotation(price_data)
            
            # Generate signal
            signal_result = self.correlation.generate_correlation_signal(
                symbol, btc_correlation, btc_dominance, sector_rotation
            )
            
            # Compile reasons
            reasons = []
            reasons.extend(btc_dominance.get('reasons', []))
            reasons.extend(btc_correlation.get('reasons', []))
            reasons.extend(sector_rotation.get('reasons', []))
            reasons.extend(signal_result.get('reasons', []))
            
            return signal_result['score'], {
                'btc_dominance': btc_dominance.get('btc_dominance_trend'),
                'altcoin_season': btc_dominance.get('altcoin_season', False),
                'btc_correlation': btc_correlation.get('correlation', 0),
                'strongest_sector': sector_rotation.get('strongest_sector'),
                'reasons': reasons[:5]
            }
            
        except Exception as e:
            log.debug(f"Correlation analysis error: {e}")
            return 0.5, {'reasons': ['Error in analysis']}
    
    def _analyze_volume(self, df: pd.DataFrame) -> tuple[float, Dict]:
        """Advanced volume analysis"""
        try:
            volume_signal = self.volume.generate_volume_signal(df)
            
            return volume_signal['score'], {
                'volume_trend': volume_signal.get('volume_trend'),
                'divergence': volume_signal.get('divergence'),
                'volume_ratio': volume_signal.get('volume_ratio', 1.0),
                'high_volume_nodes': volume_signal.get('high_volume_nodes', [])[:2],
                'reasons': volume_signal.get('reasons', [])
            }
            
        except Exception as e:
            log.debug(f"Volume analysis error: {e}")
            return 0.5, {'reasons': ['Error in analysis']}
    
    def _calculate_light_confirm_score(self, component_scores: Dict[str, float]) -> float:
        """Calculate weighted light confirmation score"""
        if not component_scores:
            return 0.5
        
        total_score = 0.0
        total_weight = 0.0
        
        for component, score in component_scores.items():
            weight = self.weights.get(component, 0.15)
            total_score += score * weight
            total_weight += weight
        
        if total_weight > 0:
            return min(0.99, max(0.01, total_score / total_weight))
        return 0.5
    
    def _print_light_confirm_output(self, signal: Signal, scores: Dict, details: Dict):
        """Print formatted light confirm output"""
        log.info("\n" + "="*60)
        log.info(f"[LIGHT CONFIRM] {signal.symbol} {signal.timeframe}")
        
        # Component scores
        if 'cross_asset' in scores:
            ca = details.get('cross_asset', {})
            log.info(f"Cross Asset: {scores['cross_asset']:.2f} | {ca.get('direction', 'HOLD')}")
        
        if 'funding_oi' in scores:
            fo = details.get('funding_oi', {})
            log.info(f"Funding/OI: {scores['funding_oi']:.2f} | {fo.get('direction', 'HOLD')} | {fo.get('funding_bias', 'NEUTRAL')}")
        
        if 'sentiment' in scores:
            se = details.get('sentiment', {})
            log.info(f"Sentiment: {scores['sentiment']:.2f} | {se.get('sentiment', 'NEUTRAL')} | F&G: {se.get('fear_greed', 50)}")
        
        if 'correlation' in scores:
            co = details.get('correlation', {})
            dom_text = "UP" if co.get('altcoin_season') else "DOWN"
            log.info(f"Correlation: {scores['correlation']:.2f} | BTC Dom: {co.get('btc_dominance', 'NEUTRAL')} ({dom_text})")
        if 'volume' in scores:
            vo = details.get('volume', {})
            log.info(f"Volume: {scores['volume']:.2f} | Trend: {vo.get('volume_trend', 'NEUTRAL')} | Ratio: {vo.get('volume_ratio', 1.0):.1f}x")
        
        log.info(f"Final Score: {signal.final_score:.2f}")
        log.info("="*60)