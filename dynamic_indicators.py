import numpy as np
import pandas as pd
from typing import Dict, List
from dataclasses import dataclass

@dataclass
class AssetProfile:
    symbol: str
    volatility_profile: str
    trend_profile: str
    volume_profile: str
    optimal_timeframes: List[str]
    indicator_settings: Dict

class DynamicIndicatorConfig:
    def __init__(self):
        self.asset_profiles = {}
        self.default_settings = {
            # Original settings
            'rsi_period': 14,
            'macd_fast': 12,
            'macd_slow': 26,
            'macd_signal': 9,
            'ema_fast': 8,
            'ema_medium': 21,
            'ema_slow': 50,
            'bb_period': 20,
            'bb_std': 2.0,
            'atr_period': 14,
            'stoch_k': 14,
            'stoch_d': 3,
            'roc_fast': 5,
            'roc_medium': 10,
            'roc_slow': 20,
            
            # ===== PHASE 1: NEW INDICATOR SETTINGS =====
            
            # Ichimoku
            'ichimoku_tenkan': 9,
            'ichimoku_kijun': 26,
            'ichimoku_senkou': 52,
            
            # Keltner Channels
            'keltner_period': 20,
            'keltner_atr_period': 10,
            'keltner_offset_atr': 2.0,
            
            # Donchian Channels
            'donchian_period': 20,
            
            # Parabolic SAR
            'psar_iaf': 0.02,
            'psar_maxaf': 0.2,
            
            # ATR Trailing Stop
            'atr_trailing_multiplier': 3.0,
            
            # Elder Ray
            'elder_ema_period': 13,
            
            # Vortex Indicator
            'vortex_period': 14,
            
            # Chande Momentum Oscillator
            'cmo_period': 9,
            
            # Chaikin Money Flow
            'cmf_period': 20,
            
            # Money Flow Index
            'mfi_period': 14,
            
            # Klinger Oscillator
            'klinger_window1': 34,
            'klinger_window2': 55,
            'klinger_window_signal': 13,
            
            # CCI
            'cci_period': 20,
            
            # Williams %R
            'williams_r_period': 14,
            
            # Stochastic RSI
            'stoch_period': 14,
            'stoch_smooth_k': 3,
            'stoch_smooth_d': 3,
            
            # Ultimate Oscillator
            'uo_window1': 7,
            'uo_window2': 14,
            'uo_window3': 28,
            
            # ADX
            'adx_period': 14,
            
            # Volume Profile
            'vprofile_window': 200,
            'vprofile_bins': 40,
            
            # TSI
            'tsi_window_fast': 25,
            'tsi_window_slow': 13,
            
            # KST
            'kst_roc1': 10,
            'kst_roc2': 15,
            'kst_roc3': 20,
            'kst_roc4': 30,
            
            # Enable flags for each indicator
            'enable_ichimoku': True,
            'enable_keltner': True,
            'enable_donchian': True,
            'enable_psar': True,
            'enable_elder_ray': True,
            'enable_vortex': True,
            'enable_cmo': True,
            'enable_cmf': True,
            'enable_obv': True,
            'enable_mfi': True,
            'enable_adl': True,
            'enable_klinger': True,
            'enable_cci': True,
            'enable_williams_r': True,
            'enable_stoch_rsi': True,
            'enable_uo': True,
            'enable_adx': True,
            'enable_vprofile': True,
            'enable_tsi': True,
            'enable_kst': True,
        }

    def analyze_asset(self, symbol: str, df: pd.DataFrame) -> AssetProfile:
        if len(df) < 100:
            return self._create_default_profile(symbol)
        
        daily_returns = df['close'].pct_change().dropna()
        std_dev = daily_returns.std()
        
        if std_dev < 0.01:
            volatility = 'LOW'
        elif std_dev < 0.03:
            volatility = 'MEDIUM'
        elif std_dev < 0.06:
            volatility = 'HIGH'
        else:
            volatility = 'EXTREME'
        
        price = df['close'].values
        trend = 'TRENDING' if price[-1] > price[int(len(price)*0.7)] else 'MEAN_REVERTING'
        volume_profile = 'LIQUID' if (df['volume'] * df['close']).mean() > 1000000 else 'MODERATE'
        timeframes = ['5m', '15m', '30m']
        settings = self._generate_indicator_settings(volatility, trend, volume_profile)
        
        profile = AssetProfile(
            symbol=symbol,
            volatility_profile=volatility,
            trend_profile=trend,
            volume_profile=volume_profile,
            optimal_timeframes=timeframes,
            indicator_settings=settings
        )
        self.asset_profiles[symbol] = profile
        return profile

    def _generate_indicator_settings(self, volatility: str, trend: str, volume: str):
        settings = self.default_settings.copy()
        
        # Adjust periods based on volatility
        if volatility == 'LOW':
            settings['rsi_period'] = 10
            settings['donchian_period'] = 15
            settings['cci_period'] = 15
        elif volatility == 'HIGH':
            settings['rsi_period'] = 18
            settings['donchian_period'] = 25
            settings['cci_period'] = 25
        
        # Adjust for trending vs mean-reverting
        if trend == 'TRENDING':
            settings['macd_fast'] = 8
            settings['macd_slow'] = 17
            settings['enable_psar'] = True
            settings['enable_adx'] = True
        else:
            settings['enable_cmf'] = True
            settings['enable_mfi'] = True
        
        return settings

    def _create_default_profile(self, symbol: str) -> AssetProfile:
        return AssetProfile(
            symbol=symbol,
            volatility_profile='MEDIUM',
            trend_profile='MEAN_REVERTING',
            volume_profile='MODERATE',
            optimal_timeframes=['5m', '15m', '30m'],
            indicator_settings=self.default_settings.copy()
        )

    def get_indicator_settings(self, symbol: str):
        if symbol in self.asset_profiles:
            return self.asset_profiles[symbol].indicator_settings
        return self.default_settings