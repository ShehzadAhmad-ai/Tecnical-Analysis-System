# risk_manager.py - Enhanced with Pro Risk Management
import math
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass
from enum import Enum
from config import Config

EPSILON = 1e-10  # Small value to prevent division by zero

class ExitReason(Enum):
    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    TRAILING_STOP = "TRAILING_STOP"
    TIME_EXIT = "TIME_EXIT"
    ADVERSE_EXCURSION = "ADVERSE_EXCURSION"
    INVALIDATION = "INVALIDATION"
    MANUAL = "MANUAL"
    UNKNOWN = "UNKNOWN"

@dataclass
class TradeProtection:
    trailing_activated: bool = False
    trailing_start_pct: float = 0.0
    trailing_distance: float = 0.0
    breakeven_activated: bool = False
    partial_tp_hit: List[float] = None
    time_exit_bars: int = 0
    adverse_excursion: float = 0.0
    invalidation_level: Optional[float] = None

@dataclass
class PortfolioHeat:
    total_exposure: float
    sector_exposure: Dict[str, float]
    correlation_risk: float
    concentration_risk: float
    margin_used: float
    risk_of_ruin: float
    heat_score: float  # 0-100
    status: str  # 'COLD', 'WARM', 'HOT', 'EXTREME'

# ==================== POSITION INTELLIGENCE ====================

def calculate_kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """
    Calculate Kelly Criterion for optimal position sizing
    Kelly % = W - [(1-W)/R] where R = avg_win/avg_loss
    """
    try:
        if avg_loss <= 0 or avg_win <= 0:
            return 0.0
        
        # Calculate win/loss ratio
        r = avg_win / (avg_loss + EPSILON)
        
        # Kelly formula
        kelly = win_rate - ((1 - win_rate) / r)
        
        # Kelly is often too aggressive, use fractional Kelly (25-50%)
        kelly = max(0.0, min(0.25, kelly * 0.25))  # Cap at 25% and use 25% of full Kelly
        
        return round(kelly, 4)
    except Exception:
        return 0.02  # Default 2%


def calculate_volatility_lot_size(portfolio_value: float, entry_price: float, 
                                  atr: float, risk_per_trade: float, 
                                  volatility_multiplier: float = 1.0) -> Dict[str, float]:
    """
    Calculate position size based on volatility (ATR)
    Higher volatility = smaller position size
    """
    try:
        if entry_price <= 0 or atr <= 0:
            return {'position_size': 0, 'position_value': 0, 'units': 0}
        
        # ATR as percentage of price
        atr_pct = atr / entry_price
        
        # Adjust risk based on volatility
        if atr_pct < 0.01:  # Very low volatility
            vol_factor = 1.2
        elif atr_pct < 0.02:  # Low volatility
            vol_factor = 1.0
        elif atr_pct < 0.03:  # Normal volatility
            vol_factor = 0.8
        elif atr_pct < 0.05:  # High volatility
            vol_factor = 0.6
        else:  # Extreme volatility
            vol_factor = 0.4
        
        # Apply multiplier
        vol_factor *= volatility_multiplier
        
        # Calculate risk amount
        risk_amount = portfolio_value * risk_per_trade * vol_factor
        
        # Position size based on risk
        position_value = risk_amount / atr_pct
        position_size = position_value / entry_price
        
        return {
            'position_size': round(position_size, 8),
            'position_value': round(position_value, 2),
            'units': round(position_size, 8),
            'risk_amount': round(risk_amount, 2),
            'volatility_factor': round(vol_factor, 2)
        }
    except Exception:
        return {'position_size': 0, 'position_value': 0, 'units': 0}


def calculate_risk_of_ruin(win_rate: float, risk_per_trade: float, 
                          account_size: float, simulations: int = 1000) -> Dict[str, float]:
    """
    Calculate risk of ruin using Monte Carlo simulation
    """
    try:
        if win_rate <= 0 or win_rate >= 1 or risk_per_trade <= 0:
            return {'ror': 1.0, 'safe': False}
        
        # Simple analytical approximation
        # Risk of Ruin = ((1 - edge) / (1 + edge)) ^ (account / risk)
        edge = 2 * win_rate - 1  # Edge over 50%
        
        if edge <= 0:
            # No edge - high risk of ruin
            ror = 1.0 - (win_rate * account_size / risk_per_trade / 100)
            ror = max(0.0, min(1.0, ror))
        else:
            # With edge
            q = (1 - edge) / (1 + edge)
            ror = q ** (account_size / risk_per_trade / 10)
        
        # Monte Carlo simulation for more accurate result
        np.random.seed(42)
        ruin_count = 0
        
        for _ in range(simulations):
            capital = account_size
            while capital > 0 and capital < account_size * 2:
                # Simulate trade
                if np.random.random() < win_rate:
                    capital += risk_per_trade * account_size * 2  # Assume 2:1 RR
                else:
                    capital -= risk_per_trade * account_size
                
                if capital <= 0:
                    ruin_count += 1
                    break
        
        mc_ror = ruin_count / simulations
        
        return {
            'ror': round(mc_ror, 4),
            'analytical_ror': round(ror, 4),
            'safe': mc_ror < 0.05,
            'edge': round(edge, 3)
        }
    except Exception:
        return {'ror': 1.0, 'safe': False}


class PortfolioHeatManager:
    """Manages portfolio heat and exposure"""
    
    def __init__(self, max_total_exposure: float = 2.0, max_sector_exposure: float = 0.5):
        self.max_total_exposure = max_total_exposure
        self.max_sector_exposure = max_sector_exposure
        self.positions = []
        self.correlation_matrix = None
    
    def calculate_portfolio_heat(self, portfolio_value: float, 
                                positions: List[Dict], 
                                correlation_data: Dict = None) -> PortfolioHeat:
        """
        Calculate portfolio heat score and risk metrics
        """
        try:
            if not positions:
                return PortfolioHeat(
                    total_exposure=0.0,
                    sector_exposure={},
                    correlation_risk=0.0,
                    concentration_risk=0.0,
                    margin_used=0.0,
                    risk_of_ruin=0.0,
                    heat_score=0.0,
                    status='COLD'
                )
            
            # Calculate total exposure
            total_exposure = sum(p.get('position_value', 0) for p in positions) / portfolio_value
            
            # Calculate sector exposure
            sector_exposure = {}
            for p in positions:
                sector = p.get('sector', 'crypto')
                value = p.get('position_value', 0)
                sector_exposure[sector] = sector_exposure.get(sector, 0) + value
            
            for sector in sector_exposure:
                sector_exposure[sector] /= portfolio_value
            
            # Concentration risk (Herfindahl index)
            weights = [p.get('position_value', 0) / portfolio_value for p in positions]
            hhi = sum(w ** 2 for w in weights)
            concentration_risk = min(1.0, hhi * 2)  # Normalize
            
            # Correlation risk
            correlation_risk = 0.0
            if correlation_data and 'matrix' in correlation_data and len(positions) > 1:
                symbols = [p.get('symbol') for p in positions]
                matrix = correlation_data['matrix']
                
                # Average absolute correlation
                corrs = []
                for i, sym1 in enumerate(symbols):
                    for j, sym2 in enumerate(symbols):
                        if i < j and sym1 in matrix.index and sym2 in matrix.columns:
                            corrs.append(abs(matrix.loc[sym1, sym2]))
                
                correlation_risk = np.mean(corrs) if corrs else 0.0
            
            # Margin used (simplified)
            margin_used = total_exposure * 0.1  # Assume 10% margin requirement
            
            # Risk of ruin (simplified)
            avg_win_rate = np.mean([p.get('win_rate', 0.5) for p in positions])
            avg_risk = np.mean([p.get('risk_per_trade', 0.02) for p in positions])
            ror_result = calculate_risk_of_ruin(avg_win_rate, avg_risk, portfolio_value)
            risk_of_ruin = ror_result['ror']
            
            # Combined heat score (0-100)
            heat_score = (
                min(100, total_exposure * 50) * 0.3 +
                concentration_risk * 100 * 0.2 +
                correlation_risk * 100 * 0.2 +
                risk_of_ruin * 100 * 0.3
            )
            
            # Status
            if heat_score < 30:
                status = 'COLD'
            elif heat_score < 60:
                status = 'WARM'
            elif heat_score < 80:
                status = 'HOT'
            else:
                status = 'EXTREME'
            
            return PortfolioHeat(
                total_exposure=round(total_exposure, 3),
                sector_exposure={k: round(v, 3) for k, v in sector_exposure.items()},
                correlation_risk=round(correlation_risk, 3),
                concentration_risk=round(concentration_risk, 3),
                margin_used=round(margin_used, 3),
                risk_of_ruin=round(risk_of_ruin, 4),
                heat_score=round(heat_score, 1),
                status=status
            )
            
        except Exception as e:
            return PortfolioHeat(
                total_exposure=0.0,
                sector_exposure={},
                correlation_risk=0.0,
                concentration_risk=0.0,
                margin_used=0.0,
                risk_of_ruin=0.0,
                heat_score=0.0,
                status='UNKNOWN'
            )


class CorrelationRiskFilter:
    """Filter trades based on correlation with existing positions"""
    
    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold
    
    def check_correlation_risk(self, symbol: str, correlation_data: Dict, 
                               existing_positions: List[Dict]) -> Tuple[bool, str, float]:
        """
        Check if new trade would create excessive correlation risk
        Returns: (allowed, reason, correlation_score)
        """
        try:
            if not existing_positions or not correlation_data:
                return True, "No existing positions or correlation data", 0.0
            
            matrix = correlation_data.get('matrix')
            if matrix is None:
                return True, "No correlation matrix", 0.0
            
            max_correlation = 0.0
            correlated_with = []
            
            for pos in existing_positions:
                pos_symbol = pos.get('symbol')
                if pos_symbol in matrix.index and symbol in matrix.columns:
                    corr = abs(matrix.loc[pos_symbol, symbol])
                    if corr > max_correlation:
                        max_correlation = corr
                    
                    if corr > self.threshold:
                        correlated_with.append(f"{pos_symbol}({corr:.2f})")
            
            if max_correlation > self.threshold:
                return False, f"High correlation with: {', '.join(correlated_with)}", max_correlation
            elif max_correlation > self.threshold * 0.7:
                return True, f"Moderate correlation ({max_correlation:.2f}) - reduce size", max_correlation
            else:
                return True, f"Low correlation ({max_correlation:.2f})", max_correlation
                
        except Exception as e:
            return True, f"Error checking correlation: {e}", 0.0


# ==================== TRADE PROTECTION ====================

class SmartTrailingStopEngine:
    """Advanced trailing stop with multiple strategies"""
    
    def __init__(self):
        self.strategies = {
            'atr': self._trail_by_atr,
            'percentage': self._trail_by_percentage,
            'parabolic': self._trail_by_parabolic,
            'swing': self._trail_by_swing
        }
    
    def calculate_trailing_stop(self, df: pd.DataFrame, entry_price: float, 
                               current_price: float, direction: str,
                               strategy: str = 'atr', params: Dict = None) -> Dict[str, Any]:
        """
        Calculate trailing stop using specified strategy
        """
        if params is None:
            params = {}
        
        if strategy in self.strategies:
            return self.strategies[strategy](df, entry_price, current_price, direction, params)
        else:
            return self._trail_by_atr(df, entry_price, current_price, direction, params)
    
    def _trail_by_atr(self, df, entry_price, current_price, direction, params):
        """Trail by ATR multiple"""
        try:
            atr_multiple = params.get('atr_multiple', 2.0)
            atr = float(df['atr'].iloc[-1]) if 'atr' in df else current_price * 0.02
            
            if direction.upper() == 'BUY':
                trail_stop = current_price - (atr * atr_multiple)
                # Ensure stop moves only up
                if 'last_stop' in params:
                    trail_stop = max(trail_stop, params['last_stop'])
            else:
                trail_stop = current_price + (atr * atr_multiple)
                # Ensure stop moves only down
                if 'last_stop' in params:
                    trail_stop = min(trail_stop, params['last_stop'])
            
            distance_pct = abs(current_price - trail_stop) / current_price
            activated = abs(current_price - entry_price) / entry_price > params.get('activation_pct', 0.02)
            
            return {
                'trailing_stop': round(trail_stop, 6),
                'distance': round(distance_pct, 4),
                'activated': activated,
                'strategy': 'atr'
            }
        except Exception:
            return {'trailing_stop': None, 'activated': False}
    
    def _trail_by_percentage(self, df, entry_price, current_price, direction, params):
        """Trail by fixed percentage"""
        try:
            trail_pct = params.get('trail_pct', 0.02)  # 2%
            
            if direction.upper() == 'BUY':
                trail_stop = current_price * (1 - trail_pct)
                if 'last_stop' in params:
                    trail_stop = max(trail_stop, params['last_stop'])
            else:
                trail_stop = current_price * (1 + trail_pct)
                if 'last_stop' in params:
                    trail_stop = min(trail_stop, params['last_stop'])
            
            activated = abs(current_price - entry_price) / entry_price > params.get('activation_pct', 0.03)
            
            return {
                'trailing_stop': round(trail_stop, 6),
                'distance': trail_pct,
                'activated': activated,
                'strategy': 'percentage'
            }
        except Exception:
            return {'trailing_stop': None, 'activated': False}
    
    def _trail_by_parabolic(self, df, entry_price, current_price, direction, params):
        """Trail using Parabolic SAR"""
        try:
            if 'psar' not in df:
                return self._trail_by_atr(df, entry_price, current_price, direction, params)
            
            psar = float(df['psar'].iloc[-1])
            
            if direction.upper() == 'BUY':
                trail_stop = max(psar, params.get('last_stop', psar))
            else:
                trail_stop = min(psar, params.get('last_stop', psar))
            
            activated = True  # PSAR always trailing
            
            return {
                'trailing_stop': round(trail_stop, 6),
                'distance': abs(current_price - trail_stop) / current_price,
                'activated': activated,
                'strategy': 'parabolic'
            }
        except Exception:
            return {'trailing_stop': None, 'activated': False}
    
    def _trail_by_swing(self, df, entry_price, current_price, direction, params):
        """Trail using swing points"""
        try:
            # Find recent swing low/high
            lookback = params.get('lookback', 20)
            recent = df.iloc[-lookback:]
            
            if direction.upper() == 'BUY':
                # Trail by most recent swing low
                swing_low = recent['low'].min()
                trail_stop = swing_low * 0.995  # Slight buffer
                
                if 'last_stop' in params:
                    trail_stop = max(trail_stop, params['last_stop'])
            else:
                # Trail by most recent swing high
                swing_high = recent['high'].max()
                trail_stop = swing_high * 1.005
                
                if 'last_stop' in params:
                    trail_stop = min(trail_stop, params['last_stop'])
            
            activated = True
            
            return {
                'trailing_stop': round(trail_stop, 6),
                'distance': abs(current_price - trail_stop) / current_price,
                'activated': activated,
                'strategy': 'swing'
            }
        except Exception:
            return {'trailing_stop': None, 'activated': False}


def calculate_partial_take_profits(entry_price: float, tp_price: float, 
                                  levels: List[Dict] = None) -> List[Dict[str, Any]]:
    """
    Advanced partial take profit planning with multiple levels
    """
    if levels is None:
        # Default: 3 levels
        levels = [
            {'pct': 0.33, 'fraction': 0.25},  # 33% of move, take 25% profit
            {'pct': 0.66, 'fraction': 0.35},  # 66% of move, take 35% profit
            {'pct': 1.0, 'fraction': 0.40}     # Full TP, take 40% profit
        ]
    
    plans = []
    if entry_price is None or tp_price is None or entry_price == tp_price:
        return plans
    
    total_move = tp_price - entry_price
    
    for i, level in enumerate(levels):
        level_price = entry_price + total_move * level['pct']
        
        plans.append({
            'level': i + 1,
            'price': round(level_price, 6),
            'fraction': level['fraction'],
            'cumulative_fraction': sum(l['fraction'] for l in levels[:i+1]),
            'pct_of_move': level['pct'],
            'note': f"Take {level['fraction']*100:.0f}% at {level['pct']*100:.0f}% of move"
        })
    
    return plans


def calculate_breakeven_stop(entry_price: float, current_price: float, 
                            direction: str, buffer_pct: float = 0.001) -> Optional[float]:
    """
    Calculate breakeven stop level
    Returns new stop price or None if not yet triggered
    """
    try:
        move_pct = abs(current_price - entry_price) / entry_price
        
        # Require minimum move to activate breakeven
        if move_pct < 0.02:  # 2% minimum
            return None
        
        if direction.upper() == 'BUY':
            # Move stop to entry + small buffer
            return round(entry_price * (1 + buffer_pct), 6)
        else:
            # Move stop to entry - small buffer
            return round(entry_price * (1 - buffer_pct), 6)
            
    except Exception:
        return None


def calculate_time_based_exit(entry_time: pd.Timestamp, current_time: pd.Timestamp,
                             max_hold_bars: int, timeframe: str) -> Tuple[bool, str]:
    """
    Check if trade should exit based on time held
    """
    try:
        # Convert timeframe to minutes
        tf_minutes = {
            '1m': 1, '5m': 5, '15m': 15, '30m': 30,
            '1h': 60, '4h': 240, '1d': 1440, '1w': 10080
        }.get(timeframe, 5)
        
        bars_held = (current_time - entry_time).total_seconds() / 60 / tf_minutes
        
        if bars_held >= max_hold_bars:
            return True, f"Max hold time reached ({bars_held:.0f} bars)"
        elif bars_held >= max_hold_bars * 0.8:
            return False, f"Approaching time exit ({bars_held:.0f}/{max_hold_bars} bars)"
        else:
            return False, f"Within time limit ({bars_held:.0f}/{max_hold_bars} bars)"
            
    except Exception:
        return False, "Time exit check failed"


class AdverseExcursionMonitor:
    """Monitor adverse price movement against position"""
    
    def __init__(self, max_adverse_pct: float = 0.03):
        self.max_adverse_pct = max_adverse_pct
    
    def calculate_adverse_excursion(self, df: pd.DataFrame, entry_price: float,
                                   entry_index: int, direction: str) -> Dict[str, Any]:
        """
        Calculate Maximum Adverse Excursion (MAE)
        """
        try:
            if entry_index >= len(df) - 1:
                return {'mae': 0.0, 'current_ae': 0.0, 'signal': 'HOLD'}
            
            # Get data after entry
            post_entry = df.iloc[entry_index + 1:]
            
            if direction.upper() == 'BUY':
                # For long positions, adverse movement is lower prices
                lowest = post_entry['low'].min()
                mae = (entry_price - lowest) / entry_price
                current_ae = (entry_price - df['low'].iloc[-1]) / entry_price
            else:
                # For short positions, adverse movement is higher prices
                highest = post_entry['high'].max()
                mae = (highest - entry_price) / entry_price
                current_ae = (df['high'].iloc[-1] - entry_price) / entry_price
            
            # Generate signal
            if mae > self.max_adverse_pct:
                signal = "EXIT"  # MAE exceeded threshold
            elif current_ae > self.max_adverse_pct * 0.8:
                signal = "CAUTION"
            else:
                signal = "HOLD"
            
            return {
                'mae': round(mae, 4),
                'current_ae': round(current_ae, 4),
                'mae_vs_threshold': round(mae / self.max_adverse_pct, 2),
                'signal': signal,
                'threshold': self.max_adverse_pct
            }
            
        except Exception as e:
            return {'mae': 0.0, 'current_ae': 0.0, 'signal': 'ERROR', 'error': str(e)}


class TradeInvalidationEngine:
    """Detect when trade thesis is invalidated"""
    
    def __init__(self):
        self.invalidation_reasons = []
    
    def check_invalidation(self, df: pd.DataFrame, entry_price: float,
                          direction: str, setup_type: str,
                          invalidation_levels: List[float] = None) -> Dict[str, Any]:
        """
        Check if trade should be invalidated
        """
        try:
            current_price = float(df['close'].iloc[-1])
            invalidation_reasons = []
            is_invalidated = False
            
            # 1. Price breaks invalidation level
            if invalidation_levels:
                for level in invalidation_levels:
                    if direction.upper() == 'BUY' and current_price < level:
                        is_invalidated = True
                        invalidation_reasons.append(f"Price broke support at {level:.6f}")
                    elif direction.upper() == 'SELL' and current_price > level:
                        is_invalidated = True
                        invalidation_reasons.append(f"Price broke resistance at {level:.6f}")
            
            # 2. Structure break (for trend following setups)
            if setup_type in ['TREND_FOLLOW', 'BREAKOUT']:
                if direction.upper() == 'BUY':
                    # Check if price broke below recent swing low
                    recent_low = df['low'].iloc[-10:].min()
                    if current_price < recent_low:
                        is_invalidated = True
                        invalidation_reasons.append(f"Structure broken - below recent low {recent_low:.6f}")
                else:
                    recent_high = df['high'].iloc[-10:].max()
                    if current_price > recent_high:
                        is_invalidated = True
                        invalidation_reasons.append(f"Structure broken - above recent high {recent_high:.6f}")
            
            # 3. Time decay (setup too old)
            if 'setup_age' in df.columns:
                age = len(df) - df['setup_age'].iloc[-1] if 'setup_age' in df else 0
                if age > 20:
                    is_invalidated = True
                    invalidation_reasons.append(f"Setup too old ({age} bars)")
            
            # 4. Volume confirmation failure
            if 'volume_ratio' in df.columns:
                vol_ratio = df['volume_ratio'].iloc[-1]
                if vol_ratio < 0.5:  # Very low volume
                    invalidation_reasons.append(f"Low volume confirmation ({vol_ratio:.2f})")
                    # Not automatically invalidated, but flagged
            
            return {
                'is_invalidated': is_invalidated,
                'reasons': invalidation_reasons,
                'confidence': 1.0 if is_invalidated else 0.0,
                'current_price': current_price
            }
            
        except Exception as e:
            return {'is_invalidated': False, 'reasons': [f"Error: {e}"], 'confidence': 0.0}


# ==================== LEGACY FUNCTIONS (ENHANCED) ====================

def _closest_zone_price(price: float, zones: Dict[str, list], direction: str, pct: float = 0.02):
    """Return closest support/resistance price"""
    if not zones or price is None:
        return None
    supports = zones.get('supports', []) or []
    resistances = zones.get('resistances', []) or []
    if direction == 'BUY':
        candidates = [s for s in supports if s < price]
        if not candidates:
            return None
        return max(candidates)
    else:
        candidates = [r for r in resistances if r > price]
        if not candidates:
            return None
        return min(candidates)


def calculate_stops(df, features: Dict[str, Any], direction: str, 
                   entry_price: float, use_structure: bool = True) -> Dict[str, Any]:
    """
    Calculate stop_loss and take_profit with enhanced features
    """
    price = entry_price
    zones = features.get('price_zones', {}) if features else {}
    result = {'stop_loss': None, 'take_profit': None, 'risk_reward': 0.0, 
              'method': 'none', 'atr': None}
    
    # ATR - with fallback
    try:
        atr = float(df['atr'].iloc[-1]) if 'atr' in df and df['atr'].iloc[-1] > 0 else entry_price * 0.02
    except Exception:
        atr = entry_price * 0.02
    result['atr'] = atr

    # MINIMUM STOP DISTANCE
    MIN_STOP_PCT = 0.005  # 0.5%
    MIN_STOP_DISTANCE = entry_price * MIN_STOP_PCT
    
    # Structure based stops
    if use_structure and zones:
        z = _closest_zone_price(price, zones, direction)
        if z is not None:
            buffer = 0.002  # 0.2%
            if direction == 'BUY':
                stop = z * (1.0 - buffer)
                if stop >= entry_price:
                    stop = entry_price - MIN_STOP_DISTANCE
                tp = entry_price + (entry_price - stop) * getattr(Config, 'ATR_TP_MULTIPLIER', 3.0)
            else:
                stop = z * (1.0 + buffer)
                if stop <= entry_price:
                    stop = entry_price + MIN_STOP_DISTANCE
                tp = entry_price - (stop - entry_price) * getattr(Config, 'ATR_TP_MULTIPLIER', 3.0)
            
            risk = abs(entry_price - stop)
            reward = abs(tp - entry_price)
            rr = reward / risk if risk > MIN_STOP_DISTANCE * 0.1 else 0
            rr = min(5.0, rr)
            
            result.update({
                'stop_loss': round(stop, 6),
                'take_profit': round(tp, 6),
                'risk_reward': round(rr, 2),
                'method': 'structure',
                'zone_price': z,
                'atr_stop_distance': round(risk / atr, 2) if atr > 0 else 0
            })
            return result

    # ATR fallback
    stop_mult = getattr(Config, 'ATR_STOP_MULTIPLIER', 1.5)
    tp_mult = getattr(Config, 'ATR_TP_MULTIPLIER', 3.0)
    
    if direction == 'BUY':
        stop = entry_price - max(atr * stop_mult, MIN_STOP_DISTANCE)
        tp = entry_price + atr * tp_mult
    else:
        stop = entry_price + max(atr * stop_mult, MIN_STOP_DISTANCE)
        tp = entry_price - atr * tp_mult
    
    # Edge cases
    if direction == 'BUY' and stop >= entry_price:
        stop = entry_price - MIN_STOP_DISTANCE
    if direction == 'SELL' and stop <= entry_price:
        stop = entry_price + MIN_STOP_DISTANCE
    
    risk = abs(entry_price - stop)
    reward = abs(tp - entry_price)
    rr = reward / risk if risk > 0 else 0
    rr = min(5.0, rr)
    
    result.update({
        'stop_loss': round(stop, 6),
        'take_profit': round(tp, 6),
        'risk_reward': round(rr, 2),
        'method': 'atr',
        'atr_stop_distance': round(risk / atr, 2) if atr > 0 else 0
    })
    return result


def calculate_position_size(portfolio_value: float, entry_price: float, 
                           stop_price: float, max_risk_pct: float = None,
                           use_kelly: bool = False, win_rate: float = None,
                           avg_win: float = None, avg_loss: float = None) -> Dict[str, Any]:
    """
    Enhanced position sizing with Kelly Criterion option
    """
    max_risk_pct = max_risk_pct or getattr(Config, 'MAX_RISK_PER_TRADE', 0.02)
    
    if entry_price is None or stop_price is None or entry_price == stop_price:
        return {'position_size': 0, 'position_value': 0, 'risk_amount': 0}

    risk_amount = portfolio_value * max_risk_pct
    
    # Apply Kelly if requested
    if use_kelly and win_rate and avg_win and avg_loss:
        kelly = calculate_kelly_criterion(win_rate, avg_win, avg_loss)
        if kelly > 0:
            risk_amount = portfolio_value * min(max_risk_pct, kelly)
    
    risk_per_unit = abs(entry_price - stop_price)
    if risk_per_unit <= 0:
        return {'position_size': 0, 'position_value': 0, 'risk_amount': 0}
    
    size = risk_amount / risk_per_unit
    position_value = size * entry_price
    
    # Cap by max position concentration
    max_pos_value = getattr(Config, 'MAX_POSITION_CONCENTRATION', 0.25) * portfolio_value
    if position_value > max_pos_value:
        size = max_pos_value / entry_price
        position_value = max_pos_value
    
    return {
        'position_size': round(size, 8),
        'position_value': round(position_value, 2),
        'risk_amount': round(risk_amount, 2),
        'risk_per_unit': round(risk_per_unit, 6),
        'kelly_used': use_kelly
    }


def validate_risk_reward(risk_reward: float, min_rr: float = None) -> Tuple[bool, str]:
    """Validate risk/reward ratio"""
    min_rr = min_rr or getattr(Config, 'MIN_RISK_REWARD', 1.5)
    if risk_reward >= min_rr:
        return True, f"rr_ok ({risk_reward:.2f} >= {min_rr:.2f})"
    return False, f"rr_too_low ({risk_reward:.2f} < {min_rr:.2f})"


def plan_partial_take_profits(entry_price: float, tp_price: float, 
                             partials: List[float] = None) -> List[Dict[str, Any]]:
    """Legacy function - now uses calculate_partial_take_profits internally"""
    if partials is None:
        partials = [0.5, 0.5]
    
    levels = []
    for i, frac in enumerate(partials):
        if i == 0:
            pct = 0.5
        else:
            pct = 1.0
        levels.append({'pct': pct, 'fraction': frac})
    
    return calculate_partial_take_profits(entry_price, tp_price, levels)


def adjust_stop_to_breakeven(entry_price: float, stop_price: float, 
                            move_price: float, trigger_pct: float = 0.5) -> float:
    """Legacy function"""
    expected_move = abs(entry_price - stop_price)
    if expected_move <= 0:
        return stop_price
    moved = abs(move_price - entry_price)
    if moved >= expected_move * trigger_pct:
        if move_price > entry_price:
            return round(entry_price * 1.0005, 6)
        else:
            return round(entry_price * 0.9995, 6)
    return stop_price