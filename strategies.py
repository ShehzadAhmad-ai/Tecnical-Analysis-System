# strategies.py
"""
Strategy Engine - Core Trading Strategies
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from config import Config

class StrategyEngine:
    """
    Trading Strategy Engine
    Runs multiple strategies and combines results
    """
    
    def __init__(self):
        """Initialize strategies"""
        self.strategies = self._load_strategies()
        print(f"Loaded {len(self.strategies)} strategies")
    
    def _load_strategies(self) -> Dict:
        """Load all enabled strategies"""
        strategies = {}
        
        # Trend Following Strategies
        if Config.STRATEGIES.get('ema_trend', True):
            strategies['ema_trend'] = self.ema_trend_strategy
        
        if Config.STRATEGIES.get('macd_crossover', True):
            strategies['macd_crossover'] = self.macd_crossover_strategy
        
        # Momentum Strategies
        if Config.STRATEGIES.get('rsi_momentum', True):
            strategies['rsi_momentum'] = self.rsi_momentum_strategy
        
        # Mean Reversion Strategies
        if Config.STRATEGIES.get('bollinger_bands', True):
            strategies['bollinger_bands'] = self.bollinger_bands_strategy
        
        # Volume Strategies
        if Config.STRATEGIES.get('volume_spike', True):
            strategies['volume_spike'] = self.volume_spike_strategy
        
        # Support/Resistance Strategies
        if Config.STRATEGIES.get('support_resistance', True):
            strategies['support_resistance'] = self.support_resistance_strategy
        
        # Smart Money Strategies
        if Config.STRATEGIES.get('smart_money', True):
            strategies['smart_money'] = self.smart_money_strategy
        
        # Pattern Strategies
        if Config.STRATEGIES.get('pattern_recognition', True):
            strategies['pattern_recognition'] = self.pattern_recognition_strategy
        
        return strategies
    
    def analyze(self, df: pd.DataFrame, indicators: Dict, 
                patterns: Dict, smart_money: Dict) -> List[Dict]:
        """
        Run all strategies on the data
        
        Args:
            df: OHLCV DataFrame
            indicators: Current indicator values
            patterns: Detected patterns
            smart_money: Smart money analysis
        
        Returns:
            List of strategy signals with details
        """
        signals = []
        
        if df.empty or len(df) < 20:
            return signals
        
        # Run each strategy
        for name, strategy_func in self.strategies.items():
            try:
                signal = strategy_func(df, indicators, patterns, smart_money)
                if signal and signal.get('action') != 'HOLD':
                    # Add strategy weight
                    weight = Config.STRATEGY_WEIGHTS.get(name, 1.0)
                    signal['confidence'] = min(1.0, signal['confidence'] * weight)
                    signal['strategy'] = name
                    signals.append(signal)
            except Exception as e:
                print(f"Error in strategy {name}: {e}")
                continue
        
        return signals
    
    # ========== STRATEGY FUNCTIONS ==========
    # Each strategy is a standalone function - Easy to add new ones!
    
    def ema_trend_strategy(self, df: pd.DataFrame, indicators: Dict, 
                          patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        EMA Trend Following Strategy
        
        Logic: Buy when price > fast EMA > medium EMA > slow EMA (bullish stack)
               Sell when price < fast EMA < medium EMA < slow EMA (bearish stack)
        
        Returns: Signal dict or None
        """
        # Get current values
        price = indicators.get('price', 0)
        ema_fast = indicators.get('ema_fast', 0)
        ema_medium = indicators.get('ema_medium', 0)
        ema_slow = indicators.get('ema_slow', 0)
        
        # Check if we have valid data
        if price == 0 or ema_fast == 0:
            return None
        
        reasons = []
        confidence = 0.0
        action = 'HOLD'
        
        # Bullish EMA stack
        if price > ema_fast > ema_medium > ema_slow:
            action = 'BUY'
            confidence = 0.75
            
            # Calculate alignment strength
            fast_to_medium = (ema_fast - ema_medium) / ema_medium * 100
            medium_to_slow = (ema_medium - ema_slow) / ema_slow * 100
            
            reasons.append(f"Bullish EMA Alignment: Price({price:.2f}) > EMA{Config.EMA_FAST}({ema_fast:.2f}) > EMA{Config.EMA_MEDIUM}({ema_medium:.2f}) > EMA{Config.EMA_SLOW}({ema_slow:.2f})")
            
            # Increase confidence based on spread
            if fast_to_medium > 0.5 and medium_to_slow > 0.5:
                confidence = 0.85
                reasons.append("Strong EMA separation")
        
        # Bearish EMA stack
        elif price < ema_fast < ema_medium < ema_slow:
            action = 'SELL'
            confidence = 0.75
            
            fast_to_medium = (ema_medium - ema_fast) / ema_fast * 100
            medium_to_slow = (ema_slow - ema_medium) / ema_medium * 100
            
            reasons.append(f"Bearish EMA Alignment: Price({price:.2f}) < EMA{Config.EMA_FAST}({ema_fast:.2f}) < EMA{Config.EMA_MEDIUM}({ema_medium:.2f}) < EMA{Config.EMA_SLOW}({ema_slow:.2f})")
            
            if fast_to_medium > 0.5 and medium_to_slow > 0.5:
                confidence = 0.85
                reasons.append("Strong EMA separation")
        
        # Partial alignment (weaker signal)
        elif price > ema_fast > ema_medium:
            action = 'BUY'
            confidence = 0.6
            reasons.append(f"Partial Bullish: Price > EMA{Config.EMA_FAST} > EMA{Config.EMA_MEDIUM}")
        
        elif price < ema_fast < ema_medium:
            action = 'SELL'
            confidence = 0.6
            reasons.append(f"Partial Bearish: Price < EMA{Config.EMA_FAST} < EMA{Config.EMA_MEDIUM}")
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['ema_fast', 'ema_medium', 'ema_slow'],
                'entry_logic': 'Enter on pullback to fast EMA',
                'exit_logic': 'Exit when EMA alignment breaks'
            }
        
        return None
    
    def rsi_momentum_strategy(self, df: pd.DataFrame, indicators: Dict,
                             patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        RSI Momentum Strategy
        
        Logic: Buy when RSI oversold (<30) and starting to rise
               Sell when RSI overbought (>70) and starting to fall
        
        Returns: Signal dict or None
        """
        rsi = indicators.get('rsi', 50)
        rsi_signal = indicators.get('rsi_signal', 0)
        
        # Get RSI values for divergence check
        if len(df) >= 10 and 'rsi' in df:
            rsi_current = df['rsi'].iloc[-1]
            rsi_prev = df['rsi'].iloc[-2]
            price_current = df['close'].iloc[-1]
            price_prev = df['close'].iloc[-2]
        else:
            return None
        
        reasons = []
        action = 'HOLD'
        confidence = 0.0
        
        # Bullish RSI conditions
        bullish_conditions = []
        
        # 1. RSI oversold
        if rsi < Config.RSI_OVERSOLD:
            bullish_conditions.append(f"RSI oversold ({rsi:.1f} < {Config.RSI_OVERSOLD})")
        
        # 2. RSI bullish divergence
        if (price_current < price_prev and  # Price making lower low
            rsi_current > rsi_prev):        # RSI making higher low
            bullish_conditions.append("Bullish RSI divergence")
        
        # 3. RSI crossing above oversold
        if rsi_signal == 1:
            bullish_conditions.append("RSI rising from oversold")
        
        if bullish_conditions:
            action = 'BUY'
            confidence = 0.65 + (len(bullish_conditions) * 0.1)
            reasons.extend(bullish_conditions)
        
        # Bearish RSI conditions
        bearish_conditions = []
        
        # 1. RSI overbought
        if rsi > Config.RSI_OVERBOUGHT:
            bearish_conditions.append(f"RSI overbought ({rsi:.1f} > {Config.RSI_OVERBOUGHT})")
        
        # 2. RSI bearish divergence
        if (price_current > price_prev and  # Price making higher high
            rsi_current < rsi_prev):        # RSI making lower high
            bearish_conditions.append("Bearish RSI divergence")
        
        # 3. RSI crossing below overbought
        if rsi_signal == -1:
            bearish_conditions.append("RSI falling from overbought")
        
        if bearish_conditions and not bullish_conditions:
            action = 'SELL'
            confidence = 0.65 + (len(bearish_conditions) * 0.1)
            reasons.extend(bearish_conditions)
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['rsi'],
                'entry_logic': 'Enter on RSI confirmation',
                'exit_logic': 'Exit when RSI reaches opposite extreme'
            }
        
        return None
    
    def macd_crossover_strategy(self, df: pd.DataFrame, indicators: Dict,
                               patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        MACD Crossover Strategy
        
        Logic: Buy when MACD histogram turns positive (bullish crossover)
               Sell when MACD histogram turns negative (bearish crossover)
        
        Returns: Signal dict or None
        """
        macd_hist = indicators.get('macd_histogram', 0)
        
        if len(df) < 5 or 'macd_histogram' not in df:
            return None
        
        # Get MACD histogram values
        hist_current = df['macd_histogram'].iloc[-1]
        hist_prev = df['macd_histogram'].iloc[-2]
        hist_prev2 = df['macd_histogram'].iloc[-3] if len(df) >= 3 else hist_prev
        
        reasons = []
        action = 'HOLD'
        confidence = 0.0
        
        # Bullish MACD crossover
        if (hist_current > 0 and  # Current histogram positive
            hist_prev <= 0 and    # Previous was negative or zero
            hist_current > hist_prev):  # Histogram rising
            
            action = 'BUY'
            confidence = 0.7
            
            reasons.append("MACD bullish crossover")
            
            # Stronger signal if histogram accelerating
            if hist_current > hist_prev > hist_prev2:
                confidence = 0.8
                reasons.append("MACD histogram accelerating bullish")
        
        # Bearish MACD crossover
        elif (hist_current < 0 and  # Current histogram negative
              hist_prev >= 0 and    # Previous was positive or zero
              hist_current < hist_prev):  # Histogram falling
            
            action = 'SELL'
            confidence = 0.7
            
            reasons.append("MACD bearish crossover")
            
            # Stronger signal if histogram accelerating
            if hist_current < hist_prev < hist_prev2:
                confidence = 0.8
                reasons.append("MACD histogram accelerating bearish")
        
        # Zero-line cross with momentum
        elif hist_current > 0 and abs(hist_current) > abs(hist_prev) * 1.5:
            action = 'BUY'
            confidence = 0.65
            reasons.append("MACD strong bullish momentum")
        
        elif hist_current < 0 and abs(hist_current) > abs(hist_prev) * 1.5:
            action = 'SELL'
            confidence = 0.65
            reasons.append("MACD strong bearish momentum")
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['macd', 'macd_histogram'],
                'entry_logic': 'Enter on crossover confirmation',
                'exit_logic': 'Exit on opposite crossover'
            }
        
        return None
    
    def bollinger_bands_strategy(self, df: pd.DataFrame, indicators: Dict,
                                patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        Bollinger Bands Strategy
        
        Logic: Buy when price touches lower band in uptrend (mean reversion)
               Sell when price touches upper band in downtrend (mean reversion)
               Also breakout strategies
        
        Returns: Signal dict or None
        """
        bb_position = indicators.get('bb_position', 0.5)
        bb_width = indicators.get('bb_width', 0)
        
        if bb_position == 0.5:  # Default value, likely not calculated
            return None
        
        reasons = []
        action = 'HOLD'
        confidence = 0.0
        
        # Check for Bollinger Squeeze (low volatility before breakout)
        if bb_width < 0.1:  # Very narrow bands
            reasons.append(f"Bollinger Squeeze (width: {bb_width:.3f})")
            
            # Wait for breakout direction
            price = indicators.get('price', 0)
            bb_upper = indicators.get('bb_upper', price * 1.1)
            bb_lower = indicators.get('bb_lower', price * 0.9)
            
            if 'bb_upper' in df and 'bb_lower' in df:
                # Check recent price action
                recent_prices = df['close'].iloc[-5:]
                recent_high = recent_prices.max()
                recent_low = recent_prices.min()
                
                # Breakout above upper band
                if recent_high > bb_upper:
                    action = 'BUY'
                    confidence = 0.75
                    reasons.append("Breakout above upper Bollinger Band")
                
                # Breakout below lower band
                elif recent_low < bb_lower:
                    action = 'SELL'
                    confidence = 0.75
                    reasons.append("Breakout below lower Bollinger Band")
        
        # Mean reversion signals
        else:
            # Price near lower band (potential buy)
            if bb_position < 0.2:  # In lower 20% of band
                action = 'BUY'
                confidence = 0.65
                reasons.append(f"Price at lower Bollinger Band (position: {bb_position:.2f})")
            
            # Price near upper band (potential sell)
            elif bb_position > 0.8:  # In upper 20% of band
                action = 'SELL'
                confidence = 0.65
                reasons.append(f"Price at upper Bollinger Band (position: {bb_position:.2f})")
        
        # Adjust confidence based on volume
        volume_ratio = indicators.get('volume_ratio', 1)
        if volume_ratio > 1.5:
            confidence = min(1.0, confidence * 1.2)
            reasons.append(f"High volume confirmation ({volume_ratio:.1f}x)")
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['bollinger_bands', 'bb_position', 'bb_width'],
                'entry_logic': 'Mean reversion or breakout entry',
                'exit_logic': 'Exit at opposite band or middle band'
            }
        
        return None
    
    def volume_spike_strategy(self, df: pd.DataFrame, indicators: Dict,
                             patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        Volume Spike Strategy
        
        Logic: High volume often precedes big moves
               Buy on high volume with price increase
               Sell on high volume with price decrease
        
        Returns: Signal dict or None
        """
        volume_ratio = indicators.get('volume_ratio', 1)
        volume_signal = indicators.get('volume_signal', 0)
        
        if volume_ratio == 1:  # Default value
            return None
        
        # Need price change data
        if len(df) < 3:
            return None
        
        current_price = df['close'].iloc[-1]
        prev_price = df['close'].iloc[-2]
        price_change_pct = (current_price - prev_price) / prev_price * 100
        
        reasons = []
        action = 'HOLD'
        confidence = 0.0
        
        # Significant volume spike
        if volume_ratio > 2.0:
            reasons.append(f"Volume spike ({volume_ratio:.1f}x average)")
            
            # High volume with price increase (bullish)
            if price_change_pct > 0.5:  # More than 0.5% up
                action = 'BUY'
                confidence = 0.7
                reasons.append(f"Price up {price_change_pct:.1f}% on high volume")
            
            # High volume with price decrease (bearish)
            elif price_change_pct < -0.5:  # More than 0.5% down
                action = 'SELL'
                confidence = 0.7
                reasons.append(f"Price down {abs(price_change_pct):.1f}% on high volume")
        
        # Moderate volume increase
        elif volume_ratio > 1.5:
            # Check for volume divergence
            if len(df) >= 10:
                price_trend = df['close'].iloc[-5:].mean() > df['close'].iloc[-10:-5].mean()
                volume_trend = df['volume'].iloc[-5:].mean() > df['volume'].iloc[-10:-5].mean()
                
                # Price going up but volume decreasing (warning)
                if price_trend and not volume_trend:
                    action = 'SELL'
                    confidence = 0.6
                    reasons.append("Price rising on decreasing volume (bearish divergence)")
                
                # Price going down but volume decreasing (bullish)
                elif not price_trend and not volume_trend:
                    action = 'BUY'
                    confidence = 0.6
                    reasons.append("Price falling on decreasing volume (bullish divergence)")
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['volume', 'volume_ratio'],
                'entry_logic': 'Enter with volume confirmation',
                'exit_logic': 'Exit when volume normalizes'
            }
        
        return None
    
    def support_resistance_strategy(self, df: pd.DataFrame, indicators: Dict,
                                   patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        Support/Resistance Strategy
        
        Logic: Buy at support with bullish confirmation
               Sell at resistance with bearish confirmation
        
        Returns: Signal dict or None
        """
        supports = indicators.get('supports', [])
        resistances = indicators.get('resistances', [])
        current_price = indicators.get('price', 0)
        
        if not supports and not resistances:
            return None
        
        reasons = []
        action = 'HOLD'
        confidence = 0.0
        
        # Check proximity to support
        for support in supports[-3:]:  # Last 3 supports
            distance_pct = (current_price - support) / current_price * 100
            
            # Price within 1% of support
            if 0 < distance_pct < 1:
                # Look for bullish confirmation
                rsi = indicators.get('rsi', 50)
                volume_ratio = indicators.get('volume_ratio', 1)
                
                confirmations = []
                
                if rsi < 50:  # RSI not overbought
                    confirmations.append(f"RSI neutral ({rsi:.1f})")
                
                if volume_ratio > 1.2:
                    confirmations.append(f"Volume above average ({volume_ratio:.1f}x)")
                
                if confirmations:
                    action = 'BUY'
                    confidence = 0.7 + (len(confirmations) * 0.05)
                    reasons.append(f"Price at support: {support:.2f}")
                    reasons.extend(confirmations)
                    break
        
        # Check proximity to resistance
        for resistance in resistances[:3]:  # First 3 resistances (closest)
            distance_pct = (resistance - current_price) / current_price * 100
            
            # Price within 1% of resistance
            if 0 < distance_pct < 1:
                # Look for bearish confirmation
                rsi = indicators.get('rsi', 50)
                volume_ratio = indicators.get('volume_ratio', 1)
                
                confirmations = []
                
                if rsi > 50:  # RSI not oversold
                    confirmations.append(f"RSI neutral ({rsi:.1f})")
                
                if volume_ratio > 1.2:
                    confirmations.append(f"Volume above average ({volume_ratio:.1f}x)")
                
                if confirmations:
                    action = 'SELL'
                    confidence = 0.7 + (len(confirmations) * 0.05)
                    reasons.append(f"Price at resistance: {resistance:.2f}")
                    reasons.extend(confirmations)
                    break
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['supports', 'resistances'],
                'entry_logic': 'Enter at S/R with confirmation',
                'exit_logic': 'Exit at next S/R level'
            }
        
        return None
    
    def smart_money_strategy(self, df: pd.DataFrame, indicators: Dict,
                            patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        Smart Money Strategy
        
        Logic: Use order blocks, FVGs, market structure
               Follow smart money concepts
        
        Returns: Signal dict or None
        """
        if not smart_money:
            return None
        
        reasons = []
        action = 'HOLD'
        confidence = 0.0
        
        current_price = indicators.get('price', 0)
        context = smart_money.get('context', {})
        order_blocks = smart_money.get('order_blocks', [])
        fvgs = smart_money.get('fair_value_gaps', [])
        structure = smart_money.get('market_structure', {})
        
        # Use market structure bias
        bias = context.get('bias', 'neutral')
        
        # Check order blocks for entries
        for block in order_blocks[-2:]:  # Last 2 order blocks
            if isinstance(block, dict):
                block_price = block.get('price', 0)
                distance_pct = abs(block_price - current_price) / current_price * 100
                
                # Price retesting order block
                if distance_pct < 1:  # Within 1%
                    if block.get('type') == 'bullish':
                        # Bullish order block retest in bullish bias
                        if bias in ['bullish', 'neutral']:
                            action = 'BUY'
                            confidence = 0.75
                            reasons.append(f"Bullish Order Block retest at {block_price:.2f}")
                            reasons.append(f"Block strength: {block.get('strength', 0.5):.2f}")
                            break
                    
                    elif block.get('type') == 'bearish':
                        # Bearish order block retest in bearish bias
                        if bias in ['bearish', 'neutral']:
                            action = 'SELL'
                            confidence = 0.75
                            reasons.append(f"Bearish Order Block retest at {block_price:.2f}")
                            reasons.append(f"Block strength: {block.get('strength', 0.5):.2f}")
                            break
        
        # Check for unfilled FVGs
        if action == 'HOLD':
            for fvg in fvgs:
                if not fvg.get('filled', True):  # Unfilled FVG
                    # Bullish FVG below price
                    if (fvg.get('direction') == 'bullish' and 
                        current_price > fvg.get('low', 0) and 
                        current_price < fvg.get('high', 0) * 1.02):
                        action = 'BUY'
                        confidence = 0.7
                        reasons.append(f"Price in Bullish FVG: {fvg.get('low', 0):.2f}-{fvg.get('high', 0):.2f}")
                        break
                    
                    # Bearish FVG above price
                    elif (fvg.get('direction') == 'bearish' and
                          current_price < fvg.get('high', 0) and 
                          current_price > fvg.get('low', 0) * 0.98):
                        action = 'SELL'
                        confidence = 0.7
                        reasons.append(f"Price in Bearish FVG: {fvg.get('low', 0):.2f}-{fvg.get('high', 0):.2f}")
                        break
        
        # Use market structure breakouts
        if action == 'HOLD' and structure.get('bos', False):
            if structure.get('trend') == 'bullish':
                action = 'BUY'
                confidence = 0.8
                reasons.append("Bullish Break of Structure (BOS)")
            elif structure.get('trend') == 'bearish':
                action = 'SELL'
                confidence = 0.8
                reasons.append("Bearish Break of Structure (BOS)")
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['smart_money', 'order_blocks', 'fvgs', 'market_structure'],
                'entry_logic': 'Enter on SMC confirmation',
                'exit_logic': 'Exit at next SMC level or structure change'
            }
        
        return None
    
    def pattern_recognition_strategy(self, df: pd.DataFrame, indicators: Dict,
                                    patterns: Dict, smart_money: Dict) -> Optional[Dict]:
        """
        Pattern Recognition Strategy
        
        Logic: Trade based on candlestick and chart patterns
        
        Returns: Signal dict or None
        """
        if not patterns:
            return None
        
        reasons = []
        action = 'HOLD'
        confidence = 0.0
        
        # Bullish patterns
        bullish_patterns = [
            'hammer', 'bullish_engulfing', 'morning_star', 'piercing_pattern',
            'three_white_soldiers', 'double_bottom', 'inverse_head_and_shoulders',
            'ascending_triangle', 'falling_wedge', 'volume_divergence_bullish'
        ]
        
        # Bearish patterns
        bearish_patterns = [
            'shooting_star', 'bearish_engulfing', 'evening_star', 'dark_cloud_cover',
            'three_black_crows', 'double_top', 'head_and_shoulders',
            'descending_triangle', 'rising_wedge', 'volume_divergence_bearish'
        ]
        
        # Check for strongest patterns
        pattern_items = list(patterns.items())
        pattern_items.sort(key=lambda x: x[1], reverse=True)  # Sort by confidence
        
        for pattern_name, pattern_confidence in pattern_items[:3]:  # Top 3 patterns
            if pattern_name in bullish_patterns:
                action = 'BUY'
                confidence = pattern_confidence * 0.9  # Scale pattern confidence
                reasons.append(f"{pattern_name.replace('_', ' ').title()} pattern")
                reasons.append(f"Pattern confidence: {pattern_confidence:.2f}")
                break
            
            elif pattern_name in bearish_patterns:
                action = 'SELL'
                confidence = pattern_confidence * 0.9
                reasons.append(f"{pattern_name.replace('_', ' ').title()} pattern")
                reasons.append(f"Pattern confidence: {pattern_confidence:.2f}")
                break
        
        # Check for pattern combinations
        if action != 'HOLD':
            # Count additional confirming patterns
            confirming_patterns = 0
            
            if action == 'BUY':
                for pattern_name in bullish_patterns:
                    if pattern_name in patterns and pattern_name != reasons[0].split()[0].lower():
                        confirming_patterns += 1
            else:
                for pattern_name in bearish_patterns:
                    if pattern_name in patterns and pattern_name != reasons[0].split()[0].lower():
                        confirming_patterns += 1
            
            if confirming_patterns > 0:
                confidence = min(1.0, confidence + (confirming_patterns * 0.05))
                reasons.append(f"{confirming_patterns} additional confirming pattern(s)")
        
        if action != 'HOLD' and confidence > 0:
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'indicators_used': ['patterns'],
                'entry_logic': 'Enter on pattern confirmation',
                'exit_logic': 'Exit at pattern target or invalidation'
            }
        
        return None
    
    # ========== UTILITY METHODS ==========
    
    def combine_signals(self, signals: List[Dict]) -> Dict:
        """
        Combine multiple strategy signals into one
        
        Args:
            signals: List of strategy signals
        
        Returns:
            Combined signal with overall confidence
        """
        if not signals:
            return {
                'action': 'HOLD',
                'confidence': 0,
                'reasons': ['No strategies generated signals'],
                'strategies_used': []
            }
        
        # Count votes for each action
        buy_signals = [s for s in signals if s['action'] == 'BUY']
        sell_signals = [s for s in signals if s['action'] == 'SELL']
        
        # Calculate weighted confidence
        if buy_signals and not sell_signals:
            # All strategies agree on BUY
            avg_confidence = sum(s['confidence'] for s in buy_signals) / len(buy_signals)
            strategies_used = [s['strategy'] for s in buy_signals]
            reasons = [f"{len(buy_signals)} strategies bullish"]
            
            # Add top reasons from each strategy
            for signal in buy_signals[:3]:  # Top 3 strategies
                if signal.get('reasons'):
                    reasons.extend(signal['reasons'][:2])  # First 2 reasons each
            
            return {
                'action': 'BUY',
                'confidence': avg_confidence,
                'reasons': reasons,
                'strategies_used': strategies_used,
                'strategy_details': buy_signals
            }
        
        elif sell_signals and not buy_signals:
            # All strategies agree on SELL
            avg_confidence = sum(s['confidence'] for s in sell_signals) / len(sell_signals)
            strategies_used = [s['strategy'] for s in sell_signals]
            reasons = [f"{len(sell_signals)} strategies bearish"]
            
            for signal in sell_signals[:3]:
                if signal.get('reasons'):
                    reasons.extend(signal['reasons'][:2])
            
            return {
                'action': 'SELL',
                'confidence': avg_confidence,
                'reasons': reasons,
                'strategies_used': strategies_used,
                'strategy_details': sell_signals
            }
        
        elif buy_signals and sell_signals:
            # Conflicting signals
            buy_strength = sum(s['confidence'] for s in buy_signals)
            sell_strength = sum(s['confidence'] for s in sell_signals)
            
            if buy_strength > sell_strength * 1.5:  # Buy much stronger
                return {
                    'action': 'BUY',
                    'confidence': buy_strength / (buy_strength + sell_strength),
                    'reasons': [f"Buy strength {buy_strength:.2f} > Sell strength {sell_strength:.2f}"],
                    'strategies_used': [s['strategy'] for s in buy_signals + sell_signals],
                    'strategy_details': buy_signals + sell_signals,
                    'conflict': True
                }
            elif sell_strength > buy_strength * 1.5:  # Sell much stronger
                return {
                    'action': 'SELL',
                    'confidence': sell_strength / (buy_strength + sell_strength),
                    'reasons': [f"Sell strength {sell_strength:.2f} > Buy strength {buy_strength:.2f}"],
                    'strategies_used': [s['strategy'] for s in buy_signals + sell_signals],
                    'strategy_details': buy_signals + sell_signals,
                    'conflict': True
                }
            else:
                # Too close, hold
                return {
                    'action': 'HOLD',
                    'confidence': max(buy_strength, sell_strength) / (buy_strength + sell_strength),
                    'reasons': [f"Conflicting signals: {len(buy_signals)}B vs {len(sell_signals)}S"],
                    'strategies_used': [s['strategy'] for s in buy_signals + sell_signals],
                    'strategy_details': buy_signals + sell_signals,
                    'conflict': True
                }
        
        # Default hold
        return {
            'action': 'HOLD',
            'confidence': 0,
            'reasons': ['No clear signal from strategies'],
            'strategies_used': []
        }
    
    def get_strategy_stats(self) -> Dict:
        """Get statistics about loaded strategies"""
        return {
            'total_strategies': len(self.strategies),
            'strategy_names': list(self.strategies.keys()),
            'enabled_in_config': {k: v for k, v in Config.STRATEGIES.items() 
                                 if k in self.strategies},
            'weights': Config.STRATEGY_WEIGHTS
        }