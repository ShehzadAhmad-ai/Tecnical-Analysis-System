# price_location.py - Enhanced with Premium/Discount Zones
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

def detect_support_resistance(df: pd.DataFrame, window: int = 20, sensitivity: float = 0.004) -> Dict[str, List[float]]:
    """
    Detect candidate S/R by local extrema over sliding window.
    Enhanced with vectorized operations.
    """
    res = {
        'supports': [], 
        'resistances': [], 
        'range_high': None, 
        'range_low': None, 
        'equilibrium': None,
        'premium_discount_zones': {}
    }
    
    try:
        if df is None or df.empty or len(df) < window * 2:
            return res
        
        current = df['close'].iloc[-1]
        
        # Vectorized swing detection
        highs = df['high'].values
        lows = df['low'].values
        
        supports = []
        resistances = []
        
        for i in range(window, len(highs) - window):
            # Local minima (support)
            if lows[i] == np.min(lows[i-window:i+window+1]):
                if lows[i] < current * (1 - sensitivity):
                    if not any(abs(lows[i] - s) < lows[i] * sensitivity for s in supports):
                        supports.append(float(lows[i]))
            
            # Local maxima (resistance)
            if highs[i] == np.max(highs[i-window:i+window+1]):
                if highs[i] > current * (1 + sensitivity):
                    if not any(abs(highs[i] - r) < highs[i] * sensitivity for r in resistances):
                        resistances.append(float(highs[i]))
        
        # Sort and take recent ones
        res['supports'] = sorted(supports)[-5:]
        res['resistances'] = sorted(resistances)[:5]
        
        # Range boundaries
        res['range_high'] = float(df['high'].iloc[-window:].max())
        res['range_low'] = float(df['low'].iloc[-window:].min())
        res['equilibrium'] = float((res['range_high'] + res['range_low']) / 2.0)
        
        # Calculate premium/discount zones
        if res['range_high'] and res['range_low']:
            total_range = res['range_high'] - res['range_low']
            if total_range > 0:
                position = (current - res['range_low']) / total_range
                res['premium_discount_zones'] = {
                    'current_zone': _get_zone_name(position),
                    'position_in_range': position,
                    'deep_discount': res['range_low'] + total_range * 0.3,
                    'discount': res['range_low'] + total_range * 0.45,
                    'equilibrium': res['equilibrium'],
                    'premium': res['range_low'] + total_range * 0.55,
                    'deep_premium': res['range_low'] + total_range * 0.7
                }
        
        return res
        
    except Exception as e:
        return res

def _get_zone_name(position: float) -> str:
    """Get zone name based on position in range"""
    if position < 0.3:
        return 'DEEP_DISCOUNT'
    elif position < 0.45:
        return 'DISCOUNT'
    elif position <= 0.55:
        return 'EQUILIBRIUM'
    elif position <= 0.7:
        return 'PREMIUM'
    else:
        return 'DEEP_PREMIUM'

def vwap_position(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Returns position of price relative to VWAP: premium/discount and distance.
    Enhanced with multiple VWAP calculations.
    """
    out = {
        'vwap': None, 
        'dist': 0.0, 
        'position': 'NEUTRAL',
        'vwap_bands': {},
        'vwap_trend': 'NEUTRAL'
    }
    
    try:
        if 'vwap' not in df or df['vwap'].isnull().all():
            return out
        
        v = float(df['vwap'].iloc[-1])
        price = float(df['close'].iloc[-1])
        dist = (price - v) / v if v else 0.0
        
        out['vwap'] = v
        out['dist'] = float(dist)
        
        # Position classification
        if dist > 0.02:
            out['position'] = 'STRONG_PREMIUM'
        elif dist > 0.01:
            out['position'] = 'PREMIUM'
        elif dist > 0.005:
            out['position'] = 'SLIGHT_PREMIUM'
        elif dist < -0.02:
            out['position'] = 'STRONG_DISCOUNT'
        elif dist < -0.01:
            out['position'] = 'DISCOUNT'
        elif dist < -0.005:
            out['position'] = 'SLIGHT_DISCOUNT'
        else:
            out['position'] = 'NEUTRAL'
        
        # VWAP bands (standard deviations)
        if len(df) > 20:
            typical_price = (df['high'] + df['low'] + df['close']) / 3
            vwap_std = (typical_price * df['volume']).rolling(20).std() / df['volume'].rolling(20).mean()
            
            out['vwap_bands'] = {
                'upper_1': v + vwap_std.iloc[-1] if not pd.isna(vwap_std.iloc[-1]) else None,
                'lower_1': v - vwap_std.iloc[-1] if not pd.isna(vwap_std.iloc[-1]) else None,
                'upper_2': v + 2 * vwap_std.iloc[-1] if not pd.isna(vwap_std.iloc[-1]) else None,
                'lower_2': v - 2 * vwap_std.iloc[-1] if not pd.isna(vwap_std.iloc[-1]) else None
            }
        
        # VWAP trend
        if len(df) > 10:
            vwap_slope = (df['vwap'].iloc[-1] - df['vwap'].iloc[-10]) / df['vwap'].iloc[-10]
            if vwap_slope > 0.01:
                out['vwap_trend'] = 'UP'
            elif vwap_slope < -0.01:
                out['vwap_trend'] = 'DOWN'
            else:
                out['vwap_trend'] = 'SIDEWAYS'
        
        return out
        
    except Exception:
        return out