import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

@dataclass
class Pattern:
    name: str
    direction: str
    reliability: float
    timeframe: str
    volume_confirmation: bool
    confirmation_candles: int
    # Phase 2 additions
    pattern_type: str  # 'HARMONIC', 'STRUCTURE', 'CANDLESTICK'
    formation_strength: float  # 0-1, how clean the pattern is
    age_bars: int  # how many bars ago pattern completed
    context_score: float  # market context alignment
    failed_pattern: bool = False
    density_score: float = 0.5  # pattern clustering strength

class PatternType(Enum):
    HARMONIC = "HARMONIC"
    STRUCTURE = "STRUCTURE"
    CANDLESTICK = "CANDLESTICK"

class HarmonicValidator:
    """Validates harmonic pattern ratios (Fibonacci)"""
    
    @staticmethod
    def validate_ab_cd(xab: float, abc: float, bcd: float, tolerance: float = 0.05) -> bool:
        """Check if AB=CD ratio holds within tolerance"""
        return abs(xab - bcd) / max(xab, bcd, 1e-8) <= tolerance
    
    @staticmethod
    def validate_bat_ratios(xab: float, abc: float, bcd: float, tolerance: float = 0.05) -> bool:
        """Bat pattern: XA=0.886, AB=0.382-0.50, BC=0.382-0.886, CD=1.618-2.618"""
        xa_ratio = xab  # Simplified
        bc_ratio = abc
        cd_ratio = bcd
        
        return (0.75 < xa_ratio < 0.95 and 
                0.30 < bc_ratio < 0.60 and
                1.50 < cd_ratio < 2.70)
    
    @staticmethod
    def validate_crab_ratios(xab: float, abc: float, bcd: float, tolerance: float = 0.05) -> bool:
        """Crab pattern: XA=0.618, AB=0.382-0.618, BC=0.382-0.886, CD=2.618-3.618"""
        xa_ratio = xab
        bc_ratio = abc
        cd_ratio = bcd
        
        return (0.55 < xa_ratio < 0.70 and
                0.30 < bc_ratio < 0.65 and
                2.50 < cd_ratio < 3.70)
    
    @staticmethod
    def validate_gartley_ratios(xab: float, abc: float, bcd: float, tolerance: float = 0.05) -> bool:
        """Gartley pattern: XA=0.618, AB=0.618, BC=0.382-0.886, CD=1.272-1.618"""
        xa_ratio = xab
        bc_ratio = abc
        cd_ratio = bcd
        
        return (0.55 < xa_ratio < 0.70 and
                0.30 < bc_ratio < 0.65 and
                1.20 < cd_ratio < 1.70)
    
    @staticmethod
    def validate_butterfly_ratios(xab: float, abc: float, bcd: float, tolerance: float = 0.05) -> bool:
        """Butterfly pattern: XA=0.786, AB=0.618, BC=0.382-0.886, CD=1.618-2.236"""
        xa_ratio = xab
        bc_ratio = abc
        cd_ratio = bcd
        
        return (0.70 < xa_ratio < 0.85 and
                0.30 < bc_ratio < 0.65 and
                1.50 < cd_ratio < 2.30)
    
    @staticmethod
    def validate_cypher_ratios(xab: float, xyz: float, bcd: float, tolerance: float = 0.05) -> bool:
        """Cypher pattern: XA=0.618, AB=0.618, BC=1.272-1.618, CD=0.786"""
        xa_ratio = xab
        bc_ratio = xyz
        cd_ratio = bcd
        
        return (0.55 < xa_ratio < 0.70 and
                1.20 < bc_ratio < 1.70 and
                0.70 < cd_ratio < 0.85)
    
    @staticmethod
    def validate_shark_ratios(xab: float, abc: float, bcd: float, tolerance: float = 0.05) -> bool:
        """Shark pattern: XA=N/A, AB=1.618, BC=1.618-2.236, CD=0.886-1.618"""
        ab_ratio = xab
        bc_ratio = abc
        cd_ratio = bcd
        
        return (1.50 < ab_ratio < 1.70 and
                1.50 < bc_ratio < 2.30 and
                0.80 < cd_ratio < 1.70)


class EnhancedPatternDetector:
    def __init__(self):
        self.pattern_reliability = {
            # Harmonic patterns
            'gartley': 0.72,
            'bat': 0.70,
            'crab': 0.75,
            'butterfly': 0.68,
            'cypher': 0.65,
            'shark': 0.63,
            
            # Structure patterns
            'head_shoulders': 0.72,
            'double_top': 0.68,
            'double_bottom': 0.68,
            'triple_top': 0.70,
            'triple_bottom': 0.70,
            'rising_wedge': 0.65,
            'falling_wedge': 0.65,
            'symmetrical_triangle': 0.62,
            'ascending_triangle': 0.66,
            'descending_triangle': 0.66,
            'flag': 0.70,
            'pennant': 0.68,
            'cup_handle': 0.74,
            'rounding_top': 0.60,
            'rounding_bottom': 0.60,
            'megaphone': 0.58,
            
            # Candlestick patterns
            'crypto_hammer': 0.65,
            'crypto_shooting_star': 0.65,
            'fair_value_gap_bullish': 0.70,
            'fair_value_gap_bearish': 0.70,
        }
        self.harmonic_validator = HarmonicValidator()

    def detect_all_patterns(self, df: pd.DataFrame) -> List[Pattern]:
        """
        Detects ALL pattern types and returns comprehensive list.
        PHASE 2: Extended with harmonic + structure patterns.
        """
        patterns = []
        if df is None or df.empty or len(df) < 20:
            return patterns

        # Detect each pattern type
        patterns.extend(self._detect_harmonic_patterns(df))
        patterns.extend(self._detect_structure_patterns(df))
        patterns.extend(self._detect_candlestick_patterns(df))
        
        # Apply context scoring & age decay
        for p in patterns:
            p.context_score = self._score_pattern_context(df, p)
            p.age_bars = len(df) - 1  # Will be updated per pattern in their detectors
        
        # Detect failed patterns
        patterns = self._flag_failed_patterns(df, patterns)
        
        # Sort by reliability + context
        patterns = sorted(
            patterns,
            key=lambda x: (x.reliability * (1.0 - 0.01 * min(x.age_bars, 100))) * x.context_score,
            reverse=True
        )
        
        return patterns

    # ==================== HARMONIC PATTERNS ====================

    def _detect_harmonic_patterns(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect 6 harmonic patterns"""
        patterns = []
        
        if len(df) < 30:
            return patterns
        
        # Recent 30 bars for pattern detection
        recent = df.iloc[-30:]
        
        # Find swing points (X, A, B, C, D)
        swings = self._find_swing_points(recent)
        
        if len(swings) < 5:
            return patterns
        
        # For simplicity, use last 5 significant swings
        x_idx, a_idx, b_idx, c_idx, d_idx = swings[-5:]
        
        x_price = float(recent.iloc[x_idx]['low'] if x_idx < len(recent) else recent['low'].min())
        a_price = float(recent.iloc[a_idx]['high'] if a_idx < len(recent) else recent['high'].max())
        b_price = float(recent.iloc[b_idx]['low'] if b_idx < len(recent) else recent['low'].min())
        c_price = float(recent.iloc[c_idx]['high'] if c_idx < len(recent) else recent['high'].max())
        d_price = float(recent.iloc[-1]['close'])
        
        # Calculate ratios
        xa = abs(a_price - x_price)
        ab = abs(b_price - a_price)
        bc = abs(c_price - b_price)
        cd = abs(d_price - c_price)
        
        # Normalize ratios for comparison
        xab = ab / xa if xa > 0 else 0
        abc = bc / ab if ab > 0 else 0
        bcd = cd / bc if bc > 0 else 0
        
        # Detect each harmonic
        if self.harmonic_validator.validate_gartley_ratios(xab, abc, bcd):
            patterns.append(Pattern(
                name='Gartley',
                direction='BUY' if d_price < b_price else 'SELL',
                reliability=self.pattern_reliability['gartley'],
                timeframe=self._infer_timeframe(df),
                volume_confirmation=self._check_volume_spike(recent, -1),
                confirmation_candles=3,
                pattern_type=PatternType.HARMONIC.value,
                formation_strength=0.85,
                age_bars=0,
                context_score=0.8
            ))
        
        if self.harmonic_validator.validate_bat_ratios(xab, abc, bcd):
            patterns.append(Pattern(
                name='Bat',
                direction='BUY' if d_price < b_price else 'SELL',
                reliability=self.pattern_reliability['bat'],
                timeframe=self._infer_timeframe(df),
                volume_confirmation=self._check_volume_spike(recent, -1),
                confirmation_candles=3,
                pattern_type=PatternType.HARMONIC.value,
                formation_strength=0.82,
                age_bars=0,
                context_score=0.8
            ))
        
        if self.harmonic_validator.validate_crab_ratios(xab, abc, bcd):
            patterns.append(Pattern(
                name='Crab',
                direction='BUY' if d_price < b_price else 'SELL',
                reliability=self.pattern_reliability['crab'],
                timeframe=self._infer_timeframe(df),
                volume_confirmation=self._check_volume_spike(recent, -1),
                confirmation_candles=3,
                pattern_type=PatternType.HARMONIC.value,
                formation_strength=0.88,
                age_bars=0,
                context_score=0.85
            ))
        
        if self.harmonic_validator.validate_butterfly_ratios(xab, abc, bcd):
            patterns.append(Pattern(
                name='Butterfly',
                direction='BUY' if d_price < b_price else 'SELL',
                reliability=self.pattern_reliability['butterfly'],
                timeframe=self._infer_timeframe(df),
                volume_confirmation=self._check_volume_spike(recent, -1),
                confirmation_candles=3,
                pattern_type=PatternType.HARMONIC.value,
                formation_strength=0.80,
                age_bars=0,
                context_score=0.78
            ))
        
        if self.harmonic_validator.validate_cypher_ratios(xab, abc, bcd):
            patterns.append(Pattern(
                name='Cypher',
                direction='BUY' if d_price < b_price else 'SELL',
                reliability=self.pattern_reliability['cypher'],
                timeframe=self._infer_timeframe(df),
                volume_confirmation=self._check_volume_spike(recent, -1),
                confirmation_candles=2,
                pattern_type=PatternType.HARMONIC.value,
                formation_strength=0.75,
                age_bars=0,
                context_score=0.75
            ))
        
        if self.harmonic_validator.validate_shark_ratios(xab, abc, bcd):
            patterns.append(Pattern(
                name='Shark',
                direction='BUY' if d_price < b_price else 'SELL',
                reliability=self.pattern_reliability['shark'],
                timeframe=self._infer_timeframe(df),
                volume_confirmation=self._check_volume_spike(recent, -1),
                confirmation_candles=3,
                pattern_type=PatternType.HARMONIC.value,
                formation_strength=0.78,
                age_bars=0,
                context_score=0.73
            ))
        
        return patterns

    # ==================== STRUCTURE PATTERNS ====================

    def _detect_structure_patterns(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect 11 structure patterns"""
        patterns = []
        
        if len(df) < 30:
            return patterns
        
        recent = df.iloc[-50:]
        
        # Head & Shoulders
        patterns.extend(self._detect_head_shoulders(recent))
        
        # Double/Triple Top/Bottom
        patterns.extend(self._detect_multiple_tops_bottoms(recent))
        
        # Wedges
        patterns.extend(self._detect_wedges(recent))
        
        # Triangles
        patterns.extend(self._detect_triangles(recent))
        
        # Flags & Pennants
        patterns.extend(self._detect_flags_pennants(recent))
        
        # Cup & Handle
        patterns.extend(self._detect_cup_handle(recent))
        
        # Rounding patterns
        patterns.extend(self._detect_rounding(recent))
        
        # Megaphone
        patterns.extend(self._detect_megaphone(recent))
        
        return patterns

    def _detect_head_shoulders(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Head & Shoulders pattern"""
        patterns = []
        try:
            if len(df) < 15:
                return patterns
            
            recent_high = df['high'].iloc[-15:].values
            recent_low = df['low'].iloc[-15:].values
            
            # Simple H&S: find 3 peaks where middle > sides
            peaks = []
            for i in range(2, len(recent_high) - 2):
                if recent_high[i] > recent_high[i-1] and recent_high[i] > recent_high[i+1]:
                    peaks.append((i, recent_high[i]))
            
            if len(peaks) >= 3:
                left_peak = peaks[0][1]
                head = peaks[1][1]
                right_peak = peaks[2][1]
                
                if head > max(left_peak, right_peak) and abs(left_peak - right_peak) / left_peak < 0.05:
                    patterns.append(Pattern(
                        name='Head & Shoulders',
                        direction='SELL',
                        reliability=self.pattern_reliability['head_shoulders'],
                        timeframe='pattern',
                        volume_confirmation=True,
                        confirmation_candles=3,
                        pattern_type=PatternType.STRUCTURE.value,
                        formation_strength=0.75,
                        age_bars=0,
                        context_score=0.80
                    ))
        except Exception:
            pass
        
        return patterns

    def _detect_multiple_tops_bottoms(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Double/Triple Top/Bottom"""
        patterns = []
        try:
            if len(df) < 20:
                return patterns
            
            recent_high = df['high'].iloc[-20:].values
            recent_low = df['low'].iloc[-20:].values
            
            # Find tops and bottoms
            tops = [i for i in range(1, len(recent_high) - 1) 
                   if recent_high[i] > recent_high[i-1] and recent_high[i] > recent_high[i+1]]
            bottoms = [i for i in range(1, len(recent_low) - 1) 
                      if recent_low[i] < recent_low[i-1] and recent_low[i] < recent_low[i+1]]
            
            # Double Top (two similar highs)
            if len(tops) >= 2:
                if abs(recent_high[tops[-1]] - recent_high[tops[-2]]) / recent_high[tops[-1]] < 0.02:
                    patterns.append(Pattern(
                        name='Double Top',
                        direction='SELL',
                        reliability=self.pattern_reliability['double_top'],
                        timeframe='pattern',
                        volume_confirmation=True,
                        confirmation_candles=2,
                        pattern_type=PatternType.STRUCTURE.value,
                        formation_strength=0.72,
                        age_bars=0,
                        context_score=0.78
                    ))
            
            # Double Bottom
            if len(bottoms) >= 2:
                if abs(recent_low[bottoms[-1]] - recent_low[bottoms[-2]]) / recent_low[bottoms[-1]] < 0.02:
                    patterns.append(Pattern(
                        name='Double Bottom',
                        direction='BUY',
                        reliability=self.pattern_reliability['double_bottom'],
                        timeframe='pattern',
                        volume_confirmation=True,
                        confirmation_candles=2,
                        pattern_type=PatternType.STRUCTURE.value,
                        formation_strength=0.72,
                        age_bars=0,
                        context_score=0.78
                    ))
            
            # Triple Top
            if len(tops) >= 3:
                if all(abs(recent_high[tops[i]] - recent_high[tops[i-1]]) / recent_high[tops[i]] < 0.02 
                       for i in range(-2, 0)):
                    patterns.append(Pattern(
                        name='Triple Top',
                        direction='SELL',
                        reliability=self.pattern_reliability['triple_top'],
                        timeframe='pattern',
                        volume_confirmation=True,
                        confirmation_candles=3,
                        pattern_type=PatternType.STRUCTURE.value,
                        formation_strength=0.78,
                        age_bars=0,
                        context_score=0.80
                    ))
            
            # Triple Bottom
            if len(bottoms) >= 3:
                if all(abs(recent_low[bottoms[i]] - recent_low[bottoms[i-1]]) / recent_low[bottoms[i]] < 0.02 
                       for i in range(-2, 0)):
                    patterns.append(Pattern(
                        name='Triple Bottom',
                        direction='BUY',
                        reliability=self.pattern_reliability['triple_bottom'],
                        timeframe='pattern',
                        volume_confirmation=True,
                        confirmation_candles=3,
                        pattern_type=PatternType.STRUCTURE.value,
                        formation_strength=0.78,
                        age_bars=0,
                        context_score=0.80
                    ))
        except Exception:
            pass
        
        return patterns

    def _detect_wedges(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Rising & Falling Wedges"""
        patterns = []
        try:
            if len(df) < 15:
                return patterns
            
            recent_high = df['high'].iloc[-15:].values
            recent_low = df['low'].iloc[-15:].values
            
            # Rising Wedge: lower highs, lower lows, higher lows
            if recent_high[-1] < recent_high[-5] and recent_low[-1] > recent_low[-5]:
                patterns.append(Pattern(
                    name='Rising Wedge',
                    direction='SELL',
                    reliability=self.pattern_reliability['rising_wedge'],
                    timeframe='pattern',
                    volume_confirmation=False,
                    confirmation_candles=2,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.68,
                    age_bars=0,
                    context_score=0.75
                ))
            
            # Falling Wedge: higher highs, higher lows, lower lows
            if recent_high[-1] > recent_high[-5] and recent_low[-1] < recent_low[-5]:
                patterns.append(Pattern(
                    name='Falling Wedge',
                    direction='BUY',
                    reliability=self.pattern_reliability['falling_wedge'],
                    timeframe='pattern',
                    volume_confirmation=False,
                    confirmation_candles=2,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.68,
                    age_bars=0,
                    context_score=0.75
                ))
        except Exception:
            pass
        
        return patterns

    def _detect_triangles(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Symmetrical, Ascending, Descending Triangles"""
        patterns = []
        try:
            if len(df) < 15:
                return patterns
            
            recent_high = df['high'].iloc[-15:].values
            recent_low = df['low'].iloc[-15:].values
            
            high_trend = np.polyfit(range(len(recent_high)), recent_high, 1)[0]
            low_trend = np.polyfit(range(len(recent_low)), recent_low, 1)[0]
            
            width = recent_high[-1] - recent_low[-1]
            width_start = recent_high[0] - recent_low[0]
            
            # Symmetrical Triangle: converging highs & lows
            if abs(high_trend) < 0.01 and abs(low_trend) < 0.01 and width < width_start * 0.7:
                patterns.append(Pattern(
                    name='Symmetrical Triangle',
                    direction='BUY',  # Could be either
                    reliability=self.pattern_reliability['symmetrical_triangle'],
                    timeframe='pattern',
                    volume_confirmation=True,
                    confirmation_candles=2,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.70,
                    age_bars=0,
                    context_score=0.72
                ))
            
            # Ascending Triangle: flat highs, rising lows
            if high_trend < 0.001 and low_trend > 0.01:
                patterns.append(Pattern(
                    name='Ascending Triangle',
                    direction='BUY',
                    reliability=self.pattern_reliability['ascending_triangle'],
                    timeframe='pattern',
                    volume_confirmation=True,
                    confirmation_candles=2,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.72,
                    age_bars=0,
                    context_score=0.74
                ))
            
            # Descending Triangle: rising lows, falling highs
            if high_trend < -0.01 and low_trend < 0.001:
                patterns.append(Pattern(
                    name='Descending Triangle',
                    direction='SELL',
                    reliability=self.pattern_reliability['descending_triangle'],
                    timeframe='pattern',
                    volume_confirmation=True,
                    confirmation_candles=2,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.72,
                    age_bars=0,
                    context_score=0.74
                ))
        except Exception:
            pass
        
        return patterns

    def _detect_flags_pennants(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Flag & Pennant patterns"""
        patterns = []
        try:
            if len(df) < 15:
                return patterns
            
            recent = df.iloc[-15:]
            
            # Flag: small consolidation after strong move
            body_range = recent['high'] - recent['low']
            avg_range = body_range.mean()
            
            if body_range.iloc[-5:].mean() < avg_range * 0.7:
                last_close = recent['close'].iloc[-1]
                prev_close = recent['close'].iloc[-10]
                
                if abs(last_close - prev_close) / prev_close > 0.02:  # Strong prior move
                    patterns.append(Pattern(
                        name='Flag',
                        direction='BUY' if last_close > prev_close else 'SELL',
                        reliability=self.pattern_reliability['flag'],
                        timeframe='pattern',
                        volume_confirmation=True,
                        confirmation_candles=2,
                        pattern_type=PatternType.STRUCTURE.value,
                        formation_strength=0.73,
                        age_bars=0,
                        context_score=0.76
                    ))
            
            # Pennant: same as flag but with converging triangular pattern
            if body_range.iloc[-5:].std() < body_range.std() * 0.6:
                patterns.append(Pattern(
                    name='Pennant',
                    direction='BUY',
                    reliability=self.pattern_reliability['pennant'],
                    timeframe='pattern',
                    volume_confirmation=True,
                    confirmation_candles=2,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.71,
                    age_bars=0,
                    context_score=0.74
                ))
        except Exception:
            pass
        
        return patterns

    def _detect_cup_handle(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Cup & Handle pattern"""
        patterns = []
        try:
            if len(df) < 30:
                return patterns
            
            recent_low = df['low'].iloc[-30:].values
            recent_high = df['high'].iloc[-30:].values
            
            # Find cup bottom
            min_idx = np.argmin(recent_low)
            
            if min_idx > 5 and min_idx < 25:
                left_side = recent_high[:min_idx].max()
                right_side = recent_high[min_idx:].max()
                
                # Cup: U-shaped with two similar rims
                if abs(left_side - right_side) / left_side < 0.05:
                    # Handle: small retracement on right
                    handle_range = recent_high[min_idx:].max() - recent_low[min_idx:].min()
                    cup_range = left_side - recent_low[min_idx]
                    
                    if handle_range < cup_range * 0.4:
                        patterns.append(Pattern(
                            name='Cup & Handle',
                            direction='BUY',
                            reliability=self.pattern_reliability['cup_handle'],
                            timeframe='pattern',
                            volume_confirmation=True,
                            confirmation_candles=3,
                            pattern_type=PatternType.STRUCTURE.value,
                            formation_strength=0.80,
                            age_bars=0,
                            context_score=0.82
                        ))
        except Exception:
            pass
        
        return patterns

    def _detect_rounding(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Rounding Top/Bottom"""
        patterns = []
        try:
            if len(df) < 20:
                return patterns
            
            recent_close = df['close'].iloc[-20:].values
            
            # Fit parabola
            x = np.arange(len(recent_close))
            z = np.polyfit(x, recent_close, 2)
            
            # If concave down -> rounding top, concave up -> rounding bottom
            if z[0] < -0.0001:  # Concave down
                patterns.append(Pattern(
                    name='Rounding Top',
                    direction='SELL',
                    reliability=self.pattern_reliability['rounding_top'],
                    timeframe='pattern',
                    volume_confirmation=False,
                    confirmation_candles=3,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.62,
                    age_bars=0,
                    context_score=0.70
                ))
            elif z[0] > 0.0001:  # Concave up
                patterns.append(Pattern(
                    name='Rounding Bottom',
                    direction='BUY',
                    reliability=self.pattern_reliability['rounding_bottom'],
                    timeframe='pattern',
                    volume_confirmation=False,
                    confirmation_candles=3,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.62,
                    age_bars=0,
                    context_score=0.70
                ))
        except Exception:
            pass
        
        return patterns

    def _detect_megaphone(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect Megaphone (Broadening) pattern"""
        patterns = []
        try:
            if len(df) < 15:
                return patterns
            
            recent_high = df['high'].iloc[-15:].values
            recent_low = df['low'].iloc[-15:].values
            
            widths = recent_high - recent_low
            
            # Widths expanding
            if widths[-1] > widths[0] * 1.3:
                patterns.append(Pattern(
                    name='Megaphone',
                    direction='SELL',
                    reliability=self.pattern_reliability['megaphone'],
                    timeframe='pattern',
                    volume_confirmation=True,
                    confirmation_candles=2,
                    pattern_type=PatternType.STRUCTURE.value,
                    formation_strength=0.60,
                    age_bars=0,
                    context_score=0.68
                ))
        except Exception:
            pass
        
        return patterns

    # ==================== CANDLESTICK PATTERNS ====================

    def _detect_candlestick_patterns(self, df: pd.DataFrame) -> List[Pattern]:
        """Detect candlestick patterns (kept from original)"""
        patterns = []
        
        if df is None or df.empty or len(df) < 5:
            return patterns
        
        current = df.iloc[-1]
        
        # Hammer
        try:
            body = abs(current['close'] - current['open'])
            lower_wick = min(current['open'], current['close']) - current['low']
            if lower_wick > body * 3 and current['close'] > current['open']:
                vol_conf = current['volume'] > df['volume'].rolling(20).mean().iloc[-1]
                patterns.append(Pattern(
                    name='Crypto Hammer',
                    direction='BUY',
                    reliability=self.pattern_reliability['crypto_hammer'],
                    timeframe='5m',
                    volume_confirmation=vol_conf,
                    confirmation_candles=1,
                    pattern_type=PatternType.CANDLESTICK.value,
                    formation_strength=0.75,
                    age_bars=0,
                    context_score=0.70
                ))
        except Exception:
            pass
        
        # Shooting Star
        try:
            body = abs(current['close'] - current['open'])
            upper_wick = current['high'] - max(current['open'], current['close'])
            if upper_wick > body * 3 and current['close'] < current['open']:
                vol_conf = current['volume'] > df['volume'].rolling(20).mean().iloc[-1]
                patterns.append(Pattern(
                    name='Crypto Shooting Star',
                    direction='SELL',
                    reliability=self.pattern_reliability['crypto_shooting_star'],
                    timeframe='5m',
                    volume_confirmation=vol_conf,
                    confirmation_candles=1,
                    pattern_type=PatternType.CANDLESTICK.value,
                    formation_strength=0.75,
                    age_bars=0,
                    context_score=0.70
                ))
        except Exception:
            pass
        
        # Fair Value Gaps
        try:
            for i in range(1, min(6, len(df) - 1)):
                c1 = df.iloc[-i - 1]
                c2 = df.iloc[-i]
                if c2['low'] > c1['high'] * 1.002:
                    patterns.append(Pattern(
                        name='Fair Value Gap Bullish',
                        direction='BUY',
                        reliability=self.pattern_reliability['fair_value_gap_bullish'],
                        timeframe='5m',
                        volume_confirmation=False,
                        confirmation_candles=3,
                        pattern_type=PatternType.CANDLESTICK.value,
                        formation_strength=0.72,
                        age_bars=i,
                        context_score=0.68
                    ))
                if c2['high'] < c1['low'] * 0.998:
                    patterns.append(Pattern(
                        name='Fair Value Gap Bearish',
                        direction='SELL',
                        reliability=self.pattern_reliability['fair_value_gap_bearish'],
                        timeframe='5m',
                        volume_confirmation=False,
                        confirmation_candles=3,
                        pattern_type=PatternType.CANDLESTICK.value,
                        formation_strength=0.72,
                        age_bars=i,
                        context_score=0.68
                    ))
        except Exception:
            pass
        
        return patterns

    # ==================== PATTERN INTELLIGENCE ====================

    def _find_swing_points(self, df: pd.DataFrame, window: int = 3) -> List[int]:
        """Find local swing highs/lows"""
        swings = []
        try:
            for i in range(window, len(df) - window):
                if (df['high'].iloc[i] > df['high'].iloc[i-window:i].max() and 
                    df['high'].iloc[i] > df['high'].iloc[i+1:i+window+1].max()):
                    swings.append(i)
                elif (df['low'].iloc[i] < df['low'].iloc[i-window:i].min() and 
                      df['low'].iloc[i] < df['low'].iloc[i+1:i+window+1].min()):
                    swings.append(i)
        except Exception:
            pass
        
        return swings

    def _infer_timeframe(self, df: pd.DataFrame) -> str:
        """Infer timeframe from index interval"""
        try:
            if len(df) > 1:
                interval = df.index[-1] - df.index[-2]
                if interval.total_seconds() < 600:
                    return '5m'
                elif interval.total_seconds() < 900:
                    return '15m'
                elif interval.total_seconds() < 1800:
                    return '30m'
                elif interval.total_seconds() < 3600:
                    return '1h'
        except Exception:
            pass
        return 'unknown'

    def _check_volume_spike(self, df: pd.DataFrame, idx: int) -> bool:
        """Check if volume on bar is elevated"""
        try:
            vol = df['volume'].iloc[idx]
            vol_avg = df['volume'].mean()
            return vol > vol_avg * 1.2
        except Exception:
            return False

    def _score_pattern_context(self, df: pd.DataFrame, pattern: Pattern) -> float:
        """Score pattern based on market context"""
        score = 0.7
        try:
            # Boost in trend
            if 'adx' in df and df['adx'].iloc[-1] > 25:
                score += 0.1
            
            # Reduce if counter to trend
            if 'ema_8' in df and 'ema_21' in df:
                price = df['close'].iloc[-1]
                e8 = df['ema_8'].iloc[-1]
                e21 = df['ema_21'].iloc[-1]
                
                if (pattern.direction == 'BUY' and price > e8 > e21) or \
                   (pattern.direction == 'SELL' and price < e8 < e21):
                    score += 0.05
            
            return min(1.0, score)
        except Exception:
            return score

    def _flag_failed_patterns(self, df: pd.DataFrame, patterns: List[Pattern]) -> List[Pattern]:
        """Detect and flag patterns that failed (invalidated)"""
        try:
            for p in patterns:
                # If pattern too old and price moved opposite direction, mark as failed
                if p.age_bars > 10:
                    if p.direction == 'BUY' and df['close'].iloc[-1] < df['close'].iloc[-10]:
                        p.failed_pattern = True
                        p.reliability *= 0.5
                    elif p.direction == 'SELL' and df['close'].iloc[-1] > df['close'].iloc[-10]:
                        p.failed_pattern = True
                        p.reliability *= 0.5
        except Exception:
            pass
        
        return patterns