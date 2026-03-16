# price_action.py - Enhanced with more patterns
import pandas as pd
import numpy as np
from typing import Dict, Any, List

def detect_candlestick_patterns(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Detects candlestick patterns with vectorized operations.
    """
    res = []
    
    try:
        if df is None or df.empty or len(df) < 5:
            return res
        
        # Convert to numpy for vectorized operations
        opens = df['open'].values
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        
        last_idx = -1
        prev_idx = -2
        
        # Body sizes
        bodies = np.abs(closes - opens)
        avg_body = np.mean(bodies[-10:]) if len(bodies) >= 10 else np.mean(bodies)
        
        # Individual candle patterns
        last_open = opens[last_idx]
        last_close = closes[last_idx]
        last_high = highs[last_idx]
        last_low = lows[last_idx]
        body = bodies[last_idx]
        
        prev_open = opens[prev_idx] if len(opens) > 1 else last_open
        prev_close = closes[prev_idx] if len(closes) > 1 else last_close
        prev_high = highs[prev_idx] if len(highs) > 1 else last_high
        prev_low = lows[prev_idx] if len(lows) > 1 else last_low
        
        # Bullish Engulfing
        if (prev_close < prev_open and  # Previous bearish
            last_close > last_open and   # Current bullish
            last_close > prev_open and   # Closes above prev open
            last_open < prev_close):     # Opens below prev close
            res.append({
                'name': 'bullish_engulfing', 
                'confidence': 0.8,
                'direction': 'BULL'
            })
        
        # Bearish Engulfing
        if (prev_close > prev_open and  # Previous bullish
            last_close < last_open and   # Current bearish
            last_open > prev_close and   # Opens above prev close
            last_close < prev_open):     # Closes below prev open
            res.append({
                'name': 'bearish_engulfing', 
                'confidence': 0.8,
                'direction': 'BEAR'
            })
        
        # Doji (indecision)
        if body < avg_body * 0.3:
            res.append({
                'name': 'doji',
                'confidence': 0.6,
                'direction': 'NEUTRAL'
            })
        
        # Hammer / Pin Bar (bullish)
        upper_wick = last_high - max(last_close, last_open)
        lower_wick = min(last_close, last_open) - last_low
        if lower_wick > body * 2 and upper_wick < body * 0.5:
            res.append({
                'name': 'hammer',
                'confidence': 0.7,
                'direction': 'BULL'
            })
        
        # Shooting Star (bearish)
        if upper_wick > body * 2 and lower_wick < body * 0.5:
            res.append({
                'name': 'shooting_star',
                'confidence': 0.7,
                'direction': 'BEAR'
            })
        
        # Marubozu (strong trend)
        if upper_wick < body * 0.1 and lower_wick < body * 0.1:
            res.append({
                'name': 'marubozu',
                'confidence': 0.75,
                'direction': 'BULL' if last_close > last_open else 'BEAR'
            })
        
        # Inside Bar
        if last_high < prev_high and last_low > prev_low:
            res.append({
                'name': 'inside_bar',
                'confidence': 0.6,
                'direction': 'NEUTRAL'
            })
        
        # Outside Bar (reversal potential)
        if last_high > prev_high and last_low < prev_low:
            res.append({
                'name': 'outside_bar',
                'confidence': 0.65,
                'direction': 'BULL' if last_close > last_open else 'BEAR'
            })
        
        # Momentum Candle
        if body > avg_body * 1.7:
            res.append({
                'name': 'momentum_candle',
                'confidence': 0.7,
                'direction': 'BULL' if last_close > last_open else 'BEAR'
            })
        
        # Breakout Candle
        if len(df) >= 10:
            recent_high = np.max(highs[-10:-1])
            recent_low = np.min(lows[-10:-1])
            
            if last_close > recent_high:
                res.append({
                    'name': 'breakout_up',
                    'confidence': 0.65,
                    'direction': 'BULL'
                })
            if last_close < recent_low:
                res.append({
                    'name': 'breakout_down',
                    'confidence': 0.65,
                    'direction': 'BEAR'
                })
        
        # Three Bar Patterns
        if len(df) >= 3:
            # Morning Star (bullish reversal)
            c3_close = closes[-3] if len(closes) >= 3 else last_close
            c3_open = opens[-3] if len(opens) >= 3 else last_open
            c2_close = closes[-2] if len(closes) >= 2 else last_close
            
            if (c3_close < c3_open and  # First bearish
                bodies[-2] < avg_body * 0.5 and  # Second small body
                last_close > last_open and  # Third bullish
                last_close > (c3_open + c3_close) / 2):  # Closes above midpoint
                res.append({
                    'name': 'morning_star',
                    'confidence': 0.8,
                    'direction': 'BULL'
                })
            
            # Evening Star (bearish reversal)
            if (c3_close > c3_open and  # First bullish
                bodies[-2] < avg_body * 0.5 and  # Second small body
                last_close < last_open and  # Third bearish
                last_close < (c3_open + c3_close) / 2):  # Closes below midpoint
                res.append({
                    'name': 'evening_star',
                    'confidence': 0.8,
                    'direction': 'BEAR'
                })
        
        return res
        
    except Exception as e:
        return res