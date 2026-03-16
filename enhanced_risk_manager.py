# enhanced_risk_manager.py - Enhanced with Pro Risk Management
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
from config import Config

# Import pro risk management features
from risk_manager import (
    calculate_kelly_criterion,
    calculate_volatility_lot_size,
    calculate_risk_of_ruin,
    PortfolioHeatManager,
    CorrelationRiskFilter,
    SmartTrailingStopEngine,
    calculate_partial_take_profits,
    calculate_breakeven_stop,
    calculate_time_based_exit,
    AdverseExcursionMonitor,
    TradeInvalidationEngine,
    ExitReason,
    PortfolioHeat
)

class RiskLevel(Enum):
    EXTREME = "EXTREME"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    VERY_LOW = "VERY_LOW"

class TradeStatus(Enum):
    ACTIVE = "ACTIVE"
    PENDING = "PENDING"
    CLOSED = "CLOSED"
    INVALIDATED = "INVALIDATED"

@dataclass
class TradeProtectionPlan:
    """Comprehensive trade protection plan"""
    trailing_stop: Dict[str, Any] = field(default_factory=dict)
    partial_tp_levels: List[Dict] = field(default_factory=list)
    breakeven_trigger: float = 0.02  # 2% move to trigger breakeven
    time_exit_bars: int = 48  # Max bars to hold
    adverse_excursion_limit: float = 0.03  # 3% max adverse move
    invalidation_levels: List[float] = field(default_factory=list)

@dataclass
class RiskProfile:
    signal_quality: str
    probability: float
    microstructure_aligned: bool
    htf_aligned: bool
    market_regime: str
    volatility_state: str
    kelly_fraction: float = 0.0
    risk_of_ruin: float = 0.0
    portfolio_heat: float = 0.0

class EnhancedRiskManager:
    def __init__(self, tech_analyzer=None):
        self.open_positions = []
        self.closed_positions = []
        self.correlation_threshold = 0.7
        self.max_sector_exposure = 0.3
        self.tech_analyzer = tech_analyzer
        self.portfolio_value = 10000.0  # Default, will be updated
        
        # Initialize pro risk management components
        self.portfolio_heat_manager = PortfolioHeatManager()
        self.correlation_filter = CorrelationRiskFilter(threshold=self.correlation_threshold)
        self.trailing_stop_engine = SmartTrailingStopEngine()
        self.adverse_monitor = AdverseExcursionMonitor()
        self.invalidation_engine = TradeInvalidationEngine()
        
        # Trade protection plans by signal quality
        self.trade_protection_plans = {
            'VERY_HIGH': TradeProtectionPlan(
                trailing_stop={'strategy': 'atr', 'atr_multiple': 2.0, 'activation_pct': 0.01},
                partial_tp_levels=[
                    {'pct': 0.33, 'fraction': 0.25},
                    {'pct': 0.66, 'fraction': 0.35},
                    {'pct': 1.0, 'fraction': 0.40}
                ],
                breakeven_trigger=0.015,
                time_exit_bars=72,
                adverse_excursion_limit=0.04
            ),
            'HIGH': TradeProtectionPlan(
                trailing_stop={'strategy': 'percentage', 'trail_pct': 0.02, 'activation_pct': 0.02},
                partial_tp_levels=[
                    {'pct': 0.5, 'fraction': 0.5},
                    {'pct': 1.0, 'fraction': 0.5}
                ],
                breakeven_trigger=0.02,
                time_exit_bars=48,
                adverse_excursion_limit=0.03
            ),
            'MEDIUM': TradeProtectionPlan(
                trailing_stop={'strategy': 'atr', 'atr_multiple': 2.5, 'activation_pct': 0.03},
                partial_tp_levels=[
                    {'pct': 1.0, 'fraction': 1.0}
                ],
                breakeven_trigger=0.025,
                time_exit_bars=36,
                adverse_excursion_limit=0.025
            ),
            'LOW': TradeProtectionPlan(
                trailing_stop={'strategy': 'percentage', 'trail_pct': 0.01, 'activation_pct': 0.04},
                partial_tp_levels=[],
                breakeven_trigger=0.03,
                time_exit_bars=24,
                adverse_excursion_limit=0.02
            )
        }
        
        self.risk_parameters = {
            'VERY_HIGH': {
                'max_risk_percent': 0.025,
                'position_size_multiplier': 1.2,
                'stop_multiplier': 1.0,
                'profit_target_multiplier': 2.5,
                'kelly_fraction': 0.25
            },
            'HIGH': {
                'max_risk_percent': 0.02,
                'position_size_multiplier': 1.0,
                'stop_multiplier': 1.2,
                'profit_target_multiplier': 2.0,
                'kelly_fraction': 0.20
            },
            'MEDIUM': {
                'max_risk_percent': 0.015,
                'position_size_multiplier': 0.8,
                'stop_multiplier': 1.5,
                'profit_target_multiplier': 1.8,
                'kelly_fraction': 0.15
            },
            'LOW': {
                'max_risk_percent': 0.01,
                'position_size_multiplier': 0.5,
                'stop_multiplier': 2.0,
                'profit_target_multiplier': 1.5,
                'kelly_fraction': 0.10
            }
        }

    def assess_trade_risk(self, df: pd.DataFrame, signal: Dict, market_regime: Dict, 
                         correlation_data: Dict = None, historical_stats: Dict = None) -> Dict:
        """
        Enhanced risk assessment with pro features
        """
        if df is None or df.empty:
            return self._high_risk_result()
        
        # Create risk profile with additional metrics
        profile = self._create_enhanced_risk_profile(df, signal, market_regime, historical_stats)
        
        # Calculate portfolio heat
        portfolio_heat = self.portfolio_heat_manager.calculate_portfolio_heat(
            self.portfolio_value, self.open_positions, correlation_data
        )
        
        # Check correlation risk
        corr_allowed, corr_reason, corr_score = self.correlation_filter.check_correlation_risk(
            signal.get('symbol', ''), correlation_data or {}, self.open_positions
        )
        
        if not corr_allowed:
            return self._correlation_risk_result(corr_reason)
        
        # Calculate risk score
        risk_score = self._calculate_enhanced_risk_score(df, profile, portfolio_heat, correlation_data)
        
        # Determine risk level
        if risk_score <= 0.2:
            level = 'VERY_LOW'
        elif risk_score <= 0.4:
            level = 'LOW'
        elif risk_score <= 0.6:
            level = 'MEDIUM'
        elif risk_score <= 0.8:
            level = 'HIGH'
        else:
            level = 'EXTREME'
        
        # Get risk parameters
        risk_params = self.risk_parameters[profile.signal_quality]
        
        # Calculate position size with Kelly and volatility adjustment
        position_result = self._calculate_enhanced_position_size(
            profile, risk_params, df, signal, historical_stats
        )
        
        # Calculate dynamic stops with trailing plan
        stops = self._calculate_enhanced_stops(df, signal, profile, risk_params)
        
        # Create trade protection plan
        protection_plan = self._create_trade_protection_plan(profile, signal, stops)
        
        # Check portfolio constraints
        portfolio_ok = self._check_portfolio_constraints(
            signal.get('symbol', ''), 
            position_result.get('position_size', 0),
            correlation_data
        )
        
        if not portfolio_ok:
            return self._high_risk_result()
        
        # Calculate risk of ruin impact
        ror_impact = self._calculate_ror_impact(profile.risk_of_ruin, position_result)
        
        return {
            'risk_level': level,
            'risk_score': round(risk_score, 3),
            'signal_quality': profile.signal_quality,
            'position_size': position_result.get('position_size', 0),
            'position_value': position_result.get('position_value', 0),
            'stop_loss': stops['stop_loss'],
            'take_profit': stops['take_profit'],
            'risk_reward': stops['risk_reward'],
            'kelly_fraction': profile.kelly_fraction,
            'risk_of_ruin': profile.risk_of_ruin,
            'portfolio_heat': portfolio_heat.heat_score,
            'correlation_score': corr_score,
            'protection_plan': protection_plan,
            'ror_impact': ror_impact,
            'recommended_action': 'TRADE' if level not in ['HIGH', 'EXTREME'] else 'AVOID',
            'risk_factors': self._compile_risk_factors(profile, portfolio_heat, risk_score)
        }

    def _create_enhanced_risk_profile(self, df, signal, market_regime, historical_stats):
        """Create enhanced risk profile with Kelly and risk of ruin"""
        prob = signal.get('probability', 0.5)
        micro = signal.get('microstructure_aligned', False)
        htf = signal.get('htf_aligned', False)
        
        # Signal quality
        if prob > 0.8 and micro and htf:
            quality = 'VERY_HIGH'
        elif prob > 0.7:
            quality = 'HIGH'
        elif prob > 0.6:
            quality = 'MEDIUM'
        else:
            quality = 'LOW'
        
        # Volatility state
        if 'atr' in df:
            atr_pct = df['atr'].iloc[-1] / df['close'].iloc[-1]
            if atr_pct < 0.005: 
                vol = 'LOW'
            elif atr_pct < 0.02: 
                vol = 'NORMAL'
            elif atr_pct < 0.04: 
                vol = 'HIGH'
            else: 
                vol = 'EXTREME'
        else:
            vol = 'NORMAL'
        
        # Calculate Kelly fraction if historical stats available
        kelly = 0.0
        if historical_stats:
            win_rate = historical_stats.get('win_rate', 0.5)
            avg_win = historical_stats.get('avg_win', 1.0)
            avg_loss = historical_stats.get('avg_loss', 1.0)
            kelly = calculate_kelly_criterion(win_rate, avg_win, avg_loss)
        
        # Calculate risk of ruin
        ror_result = calculate_risk_of_ruin(
            historical_stats.get('win_rate', 0.5) if historical_stats else 0.5,
            self.risk_parameters[quality]['max_risk_percent'],
            self.portfolio_value
        )
        
        return RiskProfile(
            signal_quality=quality,
            probability=prob,
            microstructure_aligned=micro,
            htf_aligned=htf,
            market_regime=market_regime.get('regime', 'SIDEWAYS'),
            volatility_state=vol,
            kelly_fraction=kelly,
            risk_of_ruin=ror_result['ror'],
            portfolio_heat=0.0
        )

    def _calculate_enhanced_risk_score(self, df, profile, portfolio_heat, correlation_data):
        """Enhanced risk score calculation with more factors"""
        factors = []
        weights = []
        
        # Volatility factor
        if profile.volatility_state == 'EXTREME':
            factors.append(0.9)
            weights.append(0.20)
        elif profile.volatility_state == 'HIGH':
            factors.append(0.7)
            weights.append(0.15)
        elif profile.volatility_state == 'LOW':
            factors.append(0.3)
            weights.append(0.10)
        else:
            factors.append(0.4)
            weights.append(0.10)
        
        # Signal quality factor
        quality_map = {
            'LOW': 0.8,
            'MEDIUM': 0.6,
            'HIGH': 0.4,
            'VERY_HIGH': 0.2
        }
        factors.append(quality_map.get(profile.signal_quality, 0.5))
        weights.append(0.20)
        
        # Market regime factor
        regime = profile.market_regime
        if regime in ['VOLATILE', 'BEAR_TREND']:
            factors.append(0.7)
        elif regime == 'BULL_TREND':
            factors.append(0.3)
        else:
            factors.append(0.5)
        weights.append(0.15)
        
        # Volume factor
        if len(df) > 20:
            vr = df['volume'].iloc[-1] / df['volume'].rolling(20).mean().iloc[-1]
            if vr < 0.5:
                factors.append(0.9)
            elif vr < 0.7:
                factors.append(0.7)
            elif vr > 2.0:
                factors.append(0.6)
            else:
                factors.append(0.3)
        else:
            factors.append(0.5)
        weights.append(0.10)
        
        # Portfolio heat factor
        factors.append(min(1.0, portfolio_heat.heat_score / 100))
        weights.append(0.15)
        
        # Kelly factor (lower Kelly = lower risk)
        kelly_factor = 1.0 - min(0.5, profile.kelly_fraction * 2)
        factors.append(kelly_factor)
        weights.append(0.10)
        
        # Risk of ruin factor
        ror_factor = min(1.0, profile.risk_of_ruin * 2)
        factors.append(ror_factor)
        weights.append(0.10)
        
        # Calculate weighted risk score
        risk_score = np.average(factors, weights=weights)
        
        # Apply alignment bonuses
        if profile.microstructure_aligned:
            risk_score = max(0.1, risk_score * 0.9)
        if profile.htf_aligned:
            risk_score = max(0.1, risk_score * 0.95)
        
        return min(1.0, risk_score)

    def _calculate_enhanced_position_size(self, profile, risk_params, df, signal, historical_stats):
        """Enhanced position sizing with Kelly and volatility adjustment"""
        multiplier = risk_params['position_size_multiplier']
        
        # Adjust for volatility
        if profile.volatility_state == 'EXTREME':
            multiplier *= 0.4
        elif profile.volatility_state == 'HIGH':
            multiplier *= 0.6
        elif profile.volatility_state == 'LOW':
            multiplier *= 1.1
        
        entry = signal.get('entry_price', df['close'].iloc[-1])
        stop = signal.get('sl_price', entry * 0.99)
        
        risk_per_unit = abs(entry - stop)
        if risk_per_unit <= 0:
            return {'position_size': 0, 'position_value': 0}
        
        # Base risk amount
        base_risk = Config.MAX_RISK_PER_TRADE * multiplier
        
        # Apply Kelly if available
        if profile.kelly_fraction > 0:
            kelly_risk = min(base_risk, profile.kelly_fraction)
            risk_amount = self.portfolio_value * kelly_risk
        else:
            risk_amount = self.portfolio_value * base_risk
        
        # Calculate position size
        position_size = risk_amount / risk_per_unit
        position_value = position_size * entry
        
        # Apply volatility lot sizing
        if 'atr' in df:
            atr = float(df['atr'].iloc[-1])
            vol_result = calculate_volatility_lot_size(
                self.portfolio_value, entry, atr, base_risk
            )
            position_value = min(position_value, vol_result.get('position_value', position_value))
            position_size = position_value / entry
        
        # Cap by max position concentration
        max_pos_value = Config.MAX_POSITION_CONCENTRATION * self.portfolio_value
        if position_value > max_pos_value:
            position_size = max_pos_value / entry
            position_value = max_pos_value
        
        return {
            'position_size': round(position_size, 8),
            'position_value': round(position_value, 2),
            'risk_amount': round(risk_amount, 2),
            'risk_per_unit': round(risk_per_unit, 6),
            'kelly_used': profile.kelly_fraction > 0
        }

    def _calculate_enhanced_stops(self, df, signal, profile, risk_params):
        """Enhanced stop calculation with dynamic adjustment"""
        entry = signal.get('entry_price', df['close'].iloc[-1])
        action = signal.get('direction', signal.get('action', 'HOLD'))
        
        if action == 'HOLD':
            return {'stop_loss': None, 'take_profit': None, 'risk_reward': 0}
        
        atr = df['atr'].iloc[-1] if 'atr' in df else entry * 0.02
        stop_mult = risk_params['stop_multiplier']
        profit_mult = risk_params['profit_target_multiplier']
        
        # Adjust for volatility state
        if profile.volatility_state == 'EXTREME':
            stop_mult *= 1.5
            profit_mult *= 0.8
        elif profile.volatility_state == 'HIGH':
            stop_mult *= 1.3
            profit_mult *= 0.9
        
        # Quality bonus
        if profile.signal_quality == 'VERY_HIGH':
            stop_mult *= 0.8
            profit_mult *= 1.1
        
        # Calculate stops
        if action.upper() == 'BUY':
            stop_loss = entry - atr * stop_mult
            take_profit = entry + atr * profit_mult
        else:
            stop_loss = entry + atr * stop_mult
            take_profit = entry - atr * profit_mult
        
        # Adjust using S/R if available
        if hasattr(self, 'tech_analyzer') and self.tech_analyzer:
            try:
                supports, resistances = self.tech_analyzer.find_support_resistance(df)
                if action.upper() == 'BUY' and supports:
                    cs = max([s for s in supports if s < entry], default=None)
                    if cs:
                        stop_loss = min(stop_loss, cs * 0.995)
                if action.upper() == 'SELL' and resistances:
                    cr = min([r for r in resistances if r > entry], default=None)
                    if cr:
                        stop_loss = max(stop_loss, cr * 1.005)
            except Exception:
                pass
        
        # Ensure stop is on correct side
        if action.upper() == 'BUY' and stop_loss >= entry:
            stop_loss = entry * 0.99
        if action.upper() == 'SELL' and stop_loss <= entry:
            stop_loss = entry * 1.01
        
        risk = abs(entry - stop_loss)
        reward = abs(take_profit - entry)
        rr = reward / risk if risk > 0 else 0
        
        return {
            'stop_loss': round(stop_loss, 6),
            'take_profit': round(take_profit, 6),
            'risk_reward': round(rr, 2),
            'atr_multiple_stop': round(risk / atr, 2) if atr > 0 else 0,
            'atr_multiple_target': round(reward / atr, 2) if atr > 0 else 0
        }

    def _create_trade_protection_plan(self, profile, signal, stops) -> Dict:
        """Create comprehensive trade protection plan"""
        plan = self.trade_protection_plans.get(profile.signal_quality, self.trade_protection_plans['MEDIUM'])
        
        entry = signal.get('entry_price', 0)
        tp = stops.get('take_profit', 0)
        
        # Calculate partial TP levels
        partial_tps = calculate_partial_take_profits(entry, tp, plan.partial_tp_levels) if tp > entry else []
        
        return {
            'trailing_stop': plan.trailing_stop,
            'partial_take_profits': partial_tps,
            'breakeven_trigger': plan.breakeven_trigger,
            'time_exit_bars': plan.time_exit_bars,
            'adverse_excursion_limit': plan.adverse_excursion_limit,
            'invalidation_levels': plan.invalidation_levels
        }

    def _calculate_ror_impact(self, risk_of_ruin: float, position_result: Dict) -> Dict:
        """Calculate impact of this trade on risk of ruin"""
        if risk_of_ruin <= 0:
            return {'ror_change': 0, 'significant': False}
        
        # Simplified impact calculation
        position_value = position_result.get('position_value', 0)
        position_risk = position_result.get('risk_amount', 0)
        
        # Each trade increases risk of ruin proportionally to its risk
        ror_change = risk_of_ruin * (position_risk / self.portfolio_value) * 10
        
        return {
            'ror_change': round(ror_change, 4),
            'significant': ror_change > 0.01,
            'new_ror': min(1.0, risk_of_ruin + ror_change)
        }

    def _compile_risk_factors(self, profile, portfolio_heat, risk_score) -> List[str]:
        """Compile list of risk factors"""
        factors = []
        
        if profile.volatility_state == 'EXTREME':
            factors.append("Extreme volatility")
        elif profile.volatility_state == 'HIGH':
            factors.append("High volatility")
        
        if profile.market_regime in ['VOLATILE', 'BEAR_TREND']:
            factors.append(f"Adverse regime: {profile.market_regime}")
        
        if portfolio_heat.heat_score > 70:
            factors.append(f"Portfolio heat: {portfolio_heat.heat_score:.0f}")
        
        if profile.risk_of_ruin > 0.1:
            factors.append(f"Risk of ruin: {profile.risk_of_ruin:.2%}")
        
        if profile.kelly_fraction < 0.05 and profile.signal_quality in ['VERY_HIGH', 'HIGH']:
            factors.append("Kelly suggests smaller size")
        
        return factors

    def _create_risk_profile(self, df, signal, market_regime):
        """Legacy method - kept for compatibility"""
        prob = signal.get('probability', 0.5)
        micro = signal.get('microstructure_aligned', False)
        htf = signal.get('htf_aligned', False)
        
        if prob > 0.8 and micro and htf:
            quality = 'VERY_HIGH'
        elif prob > 0.7:
            quality = 'HIGH'
        elif prob > 0.6:
            quality = 'MEDIUM'
        else:
            quality = 'LOW'
        
        if 'atr' in df:
            atr_pct = df['atr'].iloc[-1] / df['close'].iloc[-1]
            if atr_pct < 0.005: 
                vol = 'LOW'
            elif atr_pct < 0.02: 
                vol = 'NORMAL'
            elif atr_pct < 0.04: 
                vol = 'HIGH'
            else: 
                vol = 'EXTREME'
        else:
            vol = 'NORMAL'
        
        return RiskProfile(
            signal_quality=quality,
            probability=prob,
            microstructure_aligned=micro,
            htf_aligned=htf,
            market_regime=market_regime.get('regime', 'SIDEWAYS'),
            volatility_state=vol,
            kelly_fraction=0.0,
            risk_of_ruin=0.0,
            portfolio_heat=0.0
        )

    def _calculate_risk_score(self, df, profile, correlation_data):
        """Legacy method - kept for compatibility"""
        factors, weights = [], []
        
        if profile.volatility_state == 'EXTREME':
            factors.append(0.9)
            weights.append(0.25)
        elif profile.volatility_state == 'HIGH':
            factors.append(0.7)
            weights.append(0.20)
        else:
            factors.append(0.4)
            weights.append(0.15)
        
        quality_map = {'LOW': 0.8, 'MEDIUM': 0.6, 'HIGH': 0.4, 'VERY_HIGH': 0.2}
        factors.append(quality_map.get(profile.signal_quality, 0.5))
        weights.append(0.25)
        
        regime = profile.market_regime
        if regime in ['VOLATILE', 'BEAR_TREND']:
            factors.append(0.7)
        elif regime == 'BULL_TREND':
            factors.append(0.4)
        else:
            factors.append(0.5)
        weights.append(0.15)
        
        if len(df) > 20:
            vr = df['volume'].iloc[-1] / df['volume'].rolling(20).mean().iloc[-1]
            if vr < 0.7:
                factors.append(0.8)
            elif vr > 2.0:
                factors.append(0.6)
            else:
                factors.append(0.4)
        else:
            factors.append(0.6)
        weights.append(0.15)
        
        if correlation_data and 'avg_correlation' in correlation_data:
            avg_corr = correlation_data['avg_correlation']
            factors.append(0.8 if avg_corr > 0.8 else (0.6 if avg_corr > 0.6 else 0.4))
        else:
            factors.append(0.5)
        weights.append(0.10)
        
        risk_score = np.average(factors, weights=weights)
        
        if profile.microstructure_aligned:
            risk_score = max(0.1, risk_score * 0.85)
        if profile.htf_aligned:
            risk_score = max(0.1, risk_score * 0.9)
        
        return min(1.0, risk_score)

    def _calculate_position_size(self, profile, risk_params, df, signal):
        """Legacy method - kept for compatibility"""
        multiplier = risk_params['position_size_multiplier']
        if profile.volatility_state == 'EXTREME':
            multiplier *= 0.5
        
        entry = signal.get('entry_price', df['close'].iloc[-1])
        stop = signal.get('sl_price', entry * 0.99)
        risk_per_unit = abs(entry - stop)
        
        if risk_per_unit <= 0:
            return 0
        
        risk_amount = Config.MAX_RISK_PER_TRADE * multiplier
        position_size = risk_amount / risk_per_unit
        max_position_value = Config.MAX_POSITION_CONCENTRATION
        max_position_size = max_position_value / entry if entry > 0 else 0
        
        return min(position_size, max_position_size)

    def _calculate_dynamic_stops(self, df, signal, profile, risk_params):
        """Legacy method - kept for compatibility"""
        entry = signal.get('entry_price', df['close'].iloc[-1])
        action = signal.get('action', 'HOLD')
        
        if action == 'HOLD':
            return {'stop_loss': None, 'take_profit': None, 'risk_reward': 0}
        
        atr = df['atr'].iloc[-1] if 'atr' in df else entry * 0.02
        stop_mult = risk_params['stop_multiplier']
        profit_mult = risk_params['profit_target_multiplier']
        
        if profile.signal_quality == 'VERY_HIGH':
            stop_mult *= 0.8
            profit_mult *= 1.1
        
        if action == 'BUY':
            stop_loss = entry - atr * stop_mult
            take_profit = entry + atr * profit_mult
        else:
            stop_loss = entry + atr * stop_mult
            take_profit = entry - atr * profit_mult
        
        # Adjust using S/R if available
        if hasattr(self, 'tech_analyzer') and self.tech_analyzer:
            try:
                supports, resistances = self.tech_analyzer.find_support_resistance(df)
                if action == 'BUY' and supports:
                    cs = max([s for s in supports if s < entry], default=None)
                    if cs:
                        stop_loss = min(stop_loss, cs * 0.995)
                if action == 'SELL' and resistances:
                    cr = min([r for r in resistances if r > entry], default=None)
                    if cr:
                        stop_loss = max(stop_loss, cr * 1.005)
            except Exception:
                pass
        
        risk = abs(entry - stop_loss)
        reward = abs(take_profit - entry)
        rr = reward / risk if risk > 0 else 0
        
        return {
            'stop_loss': round(stop_loss, 6),
            'take_profit': round(take_profit, 6),
            'risk_reward': round(rr, 2)
        }

    def _check_portfolio_constraints(self, symbol, position_size, correlation_data):
        """Check portfolio constraints"""
        if correlation_data and 'matrix' in correlation_data:
            for pos in self.open_positions:
                p = pos.get('symbol')
                if p in correlation_data['matrix'].index and symbol in correlation_data['matrix'].columns:
                    corr = abs(correlation_data['matrix'].loc[p, symbol])
                    if corr > self.correlation_threshold:
                        return False
        
        crypto_count = sum(1 for p in self.open_positions if '/USDT' in p.get('symbol', ''))
        if crypto_count >= 10:
            return False
        
        return True

    def _high_risk_result(self):
        """Return high risk result"""
        return {
            'risk_level': 'HIGH',
            'risk_score': 1.0,
            'signal_quality': 'LOW',
            'position_size': 0,
            'position_value': 0,
            'stop_loss': None,
            'take_profit': None,
            'risk_reward': 0,
            'kelly_fraction': 0.0,
            'risk_of_ruin': 0.0,
            'portfolio_heat': 0.0,
            'correlation_score': 0.0,
            'protection_plan': {},
            'ror_impact': {},
            'recommended_action': 'AVOID',
            'risk_factors': ['High risk']
        }

    def _correlation_risk_result(self, reason: str) -> Dict:
        """Return correlation risk result"""
        return {
            'risk_level': 'HIGH',
            'risk_score': 0.9,
            'signal_quality': 'LOW',
            'position_size': 0,
            'position_value': 0,
            'stop_loss': None,
            'take_profit': None,
            'risk_reward': 0,
            'kelly_fraction': 0.0,
            'risk_of_ruin': 0.0,
            'portfolio_heat': 0.0,
            'correlation_score': 0.0,
            'protection_plan': {},
            'ror_impact': {},
            'recommended_action': 'AVOID',
            'risk_factors': [f'Correlation risk: {reason}']
        }

    def update_portfolio_value(self, new_value: float):
        """Update portfolio value"""
        self.portfolio_value = new_value

    def add_position(self, position: Dict):
        """Add position to open positions"""
        self.open_positions.append(position)

    def remove_position(self, symbol: str):
        """Remove position from open positions"""
        self.open_positions = [p for p in self.open_positions if p.get('symbol') != symbol]

    def get_portfolio_heat(self, correlation_data: Dict = None) -> PortfolioHeat:
        """Get current portfolio heat"""
        return self.portfolio_heat_manager.calculate_portfolio_heat(
            self.portfolio_value, self.open_positions, correlation_data
        )