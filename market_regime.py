# market_regime.py - Fixed version
# market_regime.py - ENHANCED VERSION
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from scipy import stats
from scipy.signal import argrelextrema
from logger import log

class MarketRegimeDetector:
    """
    Enhanced market regime detection with advanced features
    """
    
    def __init__(self):
        self.regime_history = []
        # Thresholds
        self.trend_adx_threshold = 25
        self.range_adx_threshold = 20
        self.high_vol_atr_pct = 0.03
    
    def detect_regime(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect current market regime with advanced metrics
        """
        if df is None or df.empty or len(df) < 100:
            return self._default_regime()
        
        try:
            # ===== BASIC METRICS =====
            # ADX
            adx = float(df['adx'].iloc[-1]) if 'adx' in df else 20.0
            
            # ATR%
            if 'atr' in df and df['close'].iloc[-1] > 0:
                atr_pct = float(df['atr'].iloc[-1] / df['close'].iloc[-1])
            else:
                atr_pct = 0.02
            
            # Slope
            slope = (df['close'].iloc[-1] - df['close'].iloc[-20]) / df['close'].iloc[-20] if len(df) >= 20 else 0.0
            
            # ===== ADVANCED METRICS =====
            # Hurst Exponent (trend persistence)
            hurst = self._calculate_hurst_exponent(df['close'].values)
            
            # Volatility Regime (percentile-based)
            vol_regime = self._detect_volatility_regime(df)
            
            # Liquidity Regime (volume-based)
            liq_regime = self._detect_liquidity_regime(df)
            
            # Bollinger Squeeze
            bb_squeeze, bb_intensity = self._detect_bollinger_squeeze(df)
            
            # Trending Score (0-1)
            trending_score = self._calculate_trending_score(df, hurst, adx)
            
            # Risk-On Score
            risk_on_score = self._calculate_risk_on_score(df)
            
            # Market Phase (Wyckoff)
            market_phase = self._detect_market_phase(df)
            
            # ===== DETERMINE REGIME =====
            if adx > self.trend_adx_threshold:
                # Trending market
                if slope > 0.01:
                    regime = "BULL_TREND"
                    regime_type = "TREND"
                elif slope < -0.01:
                    regime = "BEAR_TREND"
                    regime_type = "TREND"
                else:
                    regime = "SIDEWAYS"
                    regime_type = "CONSOLIDATION"
            elif adx < self.range_adx_threshold:
                # Ranging market
                regime = "RANGING"
                regime_type = "RANGE"
            else:
                # Neutral
                if atr_pct > self.high_vol_atr_pct:
                    regime = "VOLATILE"
                    regime_type = "VOLATILE"
                else:
                    regime = "SIDEWAYS"
                    regime_type = "CONSOLIDATION"
            
            # ===== COMPOSITE SCORE =====
            score = (
                min(1.0, adx / 50) * 0.2 +
                min(1.0, atr_pct / self.high_vol_atr_pct) * 0.2 +
                min(1.0, abs(slope) * 20) * 0.1 +
                trending_score * 0.3 +
                risk_on_score * 0.2
            )
            
            result = {
                'regime': regime,
                'type': regime_type,
                'score': round(score, 3),
                'atr_pct': round(atr_pct, 4),
                'adx': round(adx, 1),
                'slope': round(slope, 4),
                'hurst': round(hurst, 3),
                'volatility_regime': vol_regime,
                'liquidity_regime': liq_regime,
                'is_bollinger_squeeze': bb_squeeze,
                'squeeze_intensity': round(bb_intensity, 3),
                'trending_score': round(trending_score, 3),
                'risk_on_score': round(risk_on_score, 3),
                'market_phase': market_phase,
                'details': {
                    'trend_strength': adx,
                    'volatility': atr_pct,
                    'momentum': slope,
                    'hurst': hurst
                }
            }
            
            self.regime_history.append(result)
            return result
            
        except Exception as e:
            log.error(f"Error detecting regime: {e}")
            return self._default_regime()
    
    def _calculate_hurst_exponent(self, price_series: np.ndarray, max_lag: int = 20) -> float:
        """Calculate Hurst Exponent for trend persistence"""
        try:
            if len(price_series) < 100:
                return 0.5
            
            returns = np.diff(np.log(price_series + 1e-8))
            lags = range(2, min(max_lag, len(returns) // 4))
            tau = []
            
            for lag in lags:
                diff = np.array([returns[i] - returns[i - lag] for i in range(lag, len(returns))])
                tau.append(np.std(diff))
            
            if len(tau) > 0:
                poly = np.polyfit(np.log(lags), np.log(tau), 1)
                hurst = poly[0] / 2.0
                return max(0.0, min(1.0, hurst))
            
            return 0.5
        except Exception:
            return 0.5
    
    def _detect_volatility_regime(self, df: pd.DataFrame) -> str:
        """Detect volatility regime based on percentiles"""
        try:
            if len(df) < 100:
                return 'NORMAL'
            
            returns = df['close'].pct_change().dropna()
            hist_vol = returns.rolling(20).std() * np.sqrt(252)
            current_vol = hist_vol.iloc[-1] if not pd.isna(hist_vol.iloc[-1]) else 0
            
            vol_percentile = stats.percentileofscore(hist_vol.dropna(), current_vol) / 100
            
            if vol_percentile < 0.1:
                return 'EXTREME_LOW'
            elif vol_percentile < 0.25:
                return 'LOW'
            elif vol_percentile < 0.75:
                return 'NORMAL'
            elif vol_percentile < 0.9:
                return 'HIGH'
            else:
                return 'EXTREME_HIGH'
        except Exception:
            return 'NORMAL'
    
    def _detect_liquidity_regime(self, df: pd.DataFrame) -> str:
        """Detect liquidity regime based on volume"""
        try:
            if len(df) < 50:
                return 'NORMAL'
            
            volume = df['volume']
            volume_sma = volume.rolling(20).mean()
            current_vol_ratio = volume.iloc[-1] / volume_sma.iloc[-1] if volume_sma.iloc[-1] > 0 else 1
            volume_trend = volume.iloc[-10:].mean() / volume.iloc[-20:-10].mean() if len(volume) >= 20 else 1
            
            liquidity_score = current_vol_ratio * volume_trend
            
            if liquidity_score < 0.3:
                return 'VERY_LOW'
            elif liquidity_score < 0.7:
                return 'LOW'
            elif liquidity_score < 1.3:
                return 'NORMAL'
            elif liquidity_score < 2.0:
                return 'HIGH'
            else:
                return 'VERY_HIGH'
        except Exception:
            return 'NORMAL'
    
    def _detect_bollinger_squeeze(self, df: pd.DataFrame, period: int = 20) -> Tuple[bool, float]:
        """Detect Bollinger Band squeeze"""
        try:
            if len(df) < period + 10:
                return False, 0.0
            
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            
            upper = sma + (std * 2)
            lower = sma - (std * 2)
            
            bandwidth = (upper - lower) / sma
            hist_bandwidth = bandwidth.rolling(period * 3).mean()
            current_bandwidth = bandwidth.iloc[-1]
            hist_bandwidth_val = hist_bandwidth.iloc[-1] if not pd.isna(hist_bandwidth.iloc[-1]) else current_bandwidth
            
            if hist_bandwidth_val > 0:
                squeeze_ratio = current_bandwidth / hist_bandwidth_val
                is_squeeze = squeeze_ratio < 0.7
                intensity = max(0, min(1, (1 - squeeze_ratio) / 0.5))
                return is_squeeze, intensity
            
            return False, 0.0
        except Exception:
            return False, 0.0
    
    def _calculate_trending_score(self, df: pd.DataFrame, hurst: float, adx: float) -> float:
        """Calculate trending vs ranging score (0-1)"""
        try:
            scores = []
            
            # Hurst contribution
            if hurst > 0.5:
                hurst_score = (hurst - 0.5) * 2
            else:
                hurst_score = 0
            scores.append(max(0, min(1, hurst_score)))
            
            # ADX contribution
            adx_score = min(1, adx / 50) if adx > 0 else 0
            scores.append(adx_score)
            
            # EMA alignment
            if all(col in df for col in ['ema_8', 'ema_21', 'ema_50']):
                price = df['close'].iloc[-1]
                e8 = df['ema_8'].iloc[-1]
                e21 = df['ema_21'].iloc[-1]
                e50 = df['ema_50'].iloc[-1]
                
                if (price > e8 > e21 > e50) or (price < e8 < e21 < e50):
                    scores.append(1.0)
                elif (price > e8 and price > e21 and price > e50) or (price < e8 and price < e21 and price < e50):
                    scores.append(0.7)
                else:
                    scores.append(0.3)
            
            return np.mean(scores) if scores else 0.5
        except Exception:
            return 0.5
    
    def _calculate_risk_on_score(self, df: pd.DataFrame) -> float:
        """Calculate risk-on score (0-1)"""
        try:
            if len(df) < 50:
                return 0.5
            
            scores = []
            
            # Volume trend
            if 'volume' in df:
                vol_trend = df['volume'].iloc[-5:].mean() / df['volume'].iloc[-20:-5].mean() if len(df) >= 20 else 1
                vol_score = min(1, (vol_trend - 0.7) / 0.8) if vol_trend > 0.7 else 0
                scores.append(max(0, vol_score))
            
            # Volatility
            if 'atr' in df:
                atr_pct = df['atr'].iloc[-1] / df['close'].iloc[-1]
                if atr_pct < 0.01:
                    vol_score = 0.2
                elif atr_pct < 0.03:
                    vol_score = 0.8
                elif atr_pct < 0.06:
                    vol_score = 0.5
                else:
                    vol_score = 0.1
                scores.append(vol_score)
            
            # RSI
            if 'rsi' in df:
                rsi = df['rsi'].iloc[-1]
                if rsi > 70:
                    rsi_score = 0.9
                elif rsi > 60:
                    rsi_score = 0.8
                elif rsi > 50:
                    rsi_score = 0.6
                elif rsi > 40:
                    rsi_score = 0.4
                else:
                    rsi_score = 0.2
                scores.append(rsi_score)
            
            return np.mean(scores) if scores else 0.5
        except Exception:
            return 0.5
    
    def _detect_market_phase(self, df: pd.DataFrame) -> str:
        """Detect Wyckoff market phase"""
        try:
            if len(df) < 100:
                return 'UNKNOWN'
            
            price = df['close'].values
            volume = df['volume'].values
            
            local_max = argrelextrema(price, np.greater, order=10)[0]
            local_min = argrelextrema(price, np.less, order=10)[0]
            
            if len(local_max) < 2 or len(local_min) < 2:
                return 'UNKNOWN'
            
            recent_max_idx = [x for x in local_max if x > len(price) - 50]
            recent_min_idx = [x for x in local_min if x > len(price) - 50]
            
            recent_max = price[recent_max_idx] if recent_max_idx else []
            recent_min = price[recent_min_idx] if recent_min_idx else []
            
            recent_vol = volume[-50:]
            vol_trend = recent_vol[-10:].mean() / recent_vol[:10].mean() if len(recent_vol) >= 20 else 1
            
            if len(recent_max) >= 2 and len(recent_min) >= 2:
                last_max = recent_max[-1]
                prev_max = recent_max[-2]
                last_min = recent_min[-1]
                prev_min = recent_min[-2]
                
                if last_max > prev_max and last_min > prev_min and vol_trend > 1.1:
                    return 'MARKUP'
                elif last_max < prev_max and last_min < prev_min and vol_trend > 1.1:
                    return 'MARKDOWN'
                elif abs(last_max - prev_max) / prev_max < 0.05 and vol_trend < 0.9:
                    return 'ACCUMULATION'
                elif abs(last_max - prev_max) / prev_max < 0.05 and vol_trend > 1.2:
                    return 'DISTRIBUTION'
            
            return 'UNKNOWN'
        except Exception:
            return 'UNKNOWN'
    
    def _default_regime(self) -> Dict[str, Any]:
        return {
            'regime': 'UNKNOWN',
            'type': 'UNKNOWN',
            'score': 0.5,
            'atr_pct': 0.02,
            'adx': 20.0,
            'slope': 0.0,
            'hurst': 0.5,
            'volatility_regime': 'NORMAL',
            'liquidity_regime': 'NORMAL',
            'is_bollinger_squeeze': False,
            'squeeze_intensity': 0.0,
            'trending_score': 0.5,
            'risk_on_score': 0.5,
            'market_phase': 'UNKNOWN',
            'details': {}
        }
    
    def is_trending(self) -> bool:
        if not self.regime_history:
            return False
        return self.regime_history[-1]['type'] == 'TREND'
    
    def is_ranging(self) -> bool:
        if not self.regime_history:
            return False
        return self.regime_history[-1]['type'] in ['RANGE', 'CONSOLIDATION']