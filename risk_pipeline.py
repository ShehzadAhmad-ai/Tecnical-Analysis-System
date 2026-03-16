# risk_pipeline.py
"""
Risk Management Pipeline (Phase 6)
Refines stop loss, take profit, and entry zones based on:
- Market structure (order blocks, liquidity)
- ATR with volatility adjustment
- Signal quality
- Market regime
"""
from typing import Dict, Optional, List, Any, Tuple
import pandas as pd
import numpy as np

from config import Config
from logger import log
from signal_model import Signal, SignalStatus, EntryType
from enhanced_risk_manager import EnhancedRiskManager
from risk_manager import calculate_stops, validate_risk_reward, calculate_position_size

class RiskPipeline:
    """
    Risk Management Pipeline
    - Refines SL/TP using structure + ATR
    - Calculates optimal entry zones
    - Validates risk/reward
    - Updates signal with final risk parameters
    """
    
    def __init__(self, portfolio_value: float = 10000.0):
        self.risk_manager = EnhancedRiskManager()
        self.risk_manager.update_portfolio_value(portfolio_value)
        self.portfolio_value = portfolio_value
        
        log.info("Risk Pipeline initialized")
        log.info(f"  Portfolio Value: ${portfolio_value:,.2f}")
        log.info(f"  Max Risk/Trade: {Config.MAX_RISK_PER_TRADE:.1%}")
        log.info(f"  Min RR: {Config.MIN_RISK_REWARD}")
    
    def process_signal(self, signal: Signal, df: pd.DataFrame, 
                       market_regime: Dict, structure_data: Dict,
                       sr_data: Dict) -> Optional[Signal]:
        """
        Process a signal through risk management
        
        Args:
            signal: Signal that passed Phase 5
            df: OHLCV DataFrame
            market_regime: Market regime data
            structure_data: Market structure data (order blocks, etc)
            sr_data: Support/resistance data
        
        Returns:
            Updated signal with refined risk parameters
        """
        # Only run on signals that passed Light Confirm
        if signal.status not in [SignalStatus.LIGHT_CONFIRM_PASSED, SignalStatus.FINAL]:
            return None
        
        try:
            current_price = float(df['close'].iloc[-1])
            
            # ===== 1. ENHANCED RISK ASSESSMENT =====
            risk_assessment = self.risk_manager.assess_trade_risk(
                df=df,
                signal={
                    'probability': signal.final_score,
                    'microstructure_aligned': signal.smart_money_score > 0.6,
                    'htf_aligned': signal.mtf_score > 0.6,
                    'entry_price': current_price,
                    'sl_price': signal.stop_loss,
                    'action': signal.direction,
                    'symbol': signal.symbol
                },
                market_regime=market_regime,
                correlation_data=None,  # Can be added later
                historical_stats=None    # Can be added from performance tracker
            )
            
            # ===== 2. REFINE STOP LOSS =====
            refined_stops = self._refine_stops(
                df, signal, risk_assessment, structure_data, sr_data
            )
            
            # ===== 3. CALCULATE POSITION SIZE =====
            position = self._calculate_position_size(
                signal, refined_stops, risk_assessment
            )
            
            # ===== 4. VALIDATE RISK/REWARD =====
            rr_valid, rr_message = validate_risk_reward(refined_stops['risk_reward'])
            
            if not rr_valid:
                log.debug(f"{signal.symbol}: Risk/Reward too low: {refined_stops['risk_reward']:.2f}")
                signal.warning_flags.append(f"Low RR: {refined_stops['risk_reward']:.2f}")
                # Still continue but with warning
            
            # ===== 5. UPDATE SIGNAL =====
            signal.entry_zone_low = refined_stops['entry_zone_low']
            signal.entry_zone_high = refined_stops['entry_zone_high']
            signal.stop_loss = refined_stops['stop_loss']
            signal.take_profit = refined_stops['take_profit']
            signal.risk_reward_ratio = refined_stops['risk_reward']
            
            signal.position_size = position.get('position_size', 0)
            signal.position_value = position.get('position_value', 0)
            signal.risk_amount = position.get('risk_amount', 0)

            # Determine entry type
            signal.entry_type = self._determine_entry_type(
                current_price, refined_stops['entry_zone_low'], 
                refined_stops['entry_zone_high']
            )
            
            # Add risk metadata
            signal.warning_flags.extend(risk_assessment.get('risk_factors', []))
            
            # Update status
            signal.status = SignalStatus.RISK_PASSED
            
            # Terminal output
            self._print_risk_output(signal, risk_assessment, position)
            
            return signal
            
        except Exception as e:
            log.error(f"Error in risk pipeline for {signal.symbol}: {e}")
            return signal  # Return original signal on error
    
    def _refine_stops(self, df: pd.DataFrame, signal: Signal,
                     risk_assessment: Dict, structure_data: Dict,
                     sr_data: Dict) -> Dict[str, float]:
        """
        Refine stop loss and take profit using multiple factors
        """
        current_price = float(df['close'].iloc[-1])
        atr = float(df['atr'].iloc[-1]) if 'atr' in df else current_price * 0.02
        
        # Start with risk assessment stops
        stop_loss = risk_assessment.get('stop_loss')
        take_profit = risk_assessment.get('take_profit')
        
        if stop_loss is None or take_profit is None:
            # Fallback to basic calculation
            basic_stops = calculate_stops(
                df, 
                features={'price_zones': sr_data},
                direction=signal.direction,
                entry_price=current_price,
                use_structure=True
            )
            stop_loss = basic_stops['stop_loss']
            take_profit = basic_stops['take_profit']
        
        # ===== REFINE USING ORDER BLOCKS =====
        order_blocks = structure_data.get('order_blocks', [])
        
        if signal.direction == 'BUY':
            # Look for order blocks below price for better stop
            buy_blocks = [ob for ob in order_blocks 
                         if ob.get('type') == 'BULLISH_OB' 
                         and ob.get('price', 0) < current_price]
            
            if buy_blocks:
                # Use the closest order block for stop
                closest_block = max(buy_blocks, key=lambda x: x.get('price', 0))
                block_price = closest_block.get('price', 0)
                # Place stop just below the order block
                structure_stop = block_price * 0.995
                # Use the tighter stop (higher for longs)
                stop_loss = max(stop_loss, structure_stop)
        
        else:  # SELL
            # Look for order blocks above price for better stop
            sell_blocks = [ob for ob in order_blocks 
                          if ob.get('type') == 'BEARISH_OB'
                          and ob.get('price', 0) > current_price]
            
            if sell_blocks:
                # Use the closest order block for stop
                closest_block = min(sell_blocks, key=lambda x: x.get('price', 0))
                block_price = closest_block.get('price', 0)
                # Place stop just above the order block
                structure_stop = block_price * 1.005
                # Use the tighter stop (lower for shorts)
                stop_loss = min(stop_loss, structure_stop)
        
        # ===== REFINE TAKE PROFIT USING LIQUIDITY =====
        liquidity_data = structure_data.get('liquidity_sweep_severity', [])
        
        if signal.direction == 'BUY':
            # Look for liquidity above (resistance) for TP
            resistances = sr_data.get('resistances', [])
            above_resistances = [r for r in resistances if r > current_price]
            if above_resistances:
                # Target nearest resistance
                target = min(above_resistances) * 0.998
                # Use the more conservative TP
                take_profit = min(take_profit, target)
        
        else:  # SELL
            # Look for liquidity below (support) for TP
            supports = sr_data.get('supports', [])
            below_supports = [s for s in supports if s < current_price]
            if below_supports:
                # Target nearest support
                target = max(below_supports) * 1.002
                # Use the more conservative TP
                take_profit = max(take_profit, target)
        
        # ===== CALCULATE ENTRY ZONE =====
        entry_zone_low, entry_zone_high = self._calculate_entry_zone(
            current_price, signal.direction, atr, sr_data
        )
        
        # Calculate final risk/reward
        risk = abs(current_price - stop_loss)
        reward = abs(take_profit - current_price)
        rr = reward / risk if risk > 0 else 0
        
        return {
            'stop_loss': round(stop_loss, 6),
            'take_profit': round(take_profit, 6),
            'entry_zone_low': round(entry_zone_low, 6),
            'entry_zone_high': round(entry_zone_high, 6),
            'risk_reward': round(rr, 2)
        }
    
    def _calculate_entry_zone(self, price: float, direction: str,
                             atr: float, sr_data: Dict) -> Tuple[float, float]:
        """
        Calculate optimal entry zone based on current price and structure
        """
        if direction == 'BUY':
            # Entry zone: current price down to 0.5 ATR below
            low = price - (atr * 0.5)
            high = price
            
            # Adjust using support levels
            supports = sr_data.get('supports', [])
            near_supports = [s for s in supports if s < price and s > low]
            if near_supports:
                # Use the highest support as low
                low = max(near_supports)
        
        else:  # SELL
            # Entry zone: current price up to 0.5 ATR above
            low = price
            high = price + (atr * 0.5)
            
            # Adjust using resistance levels
            resistances = sr_data.get('resistances', [])
            near_resistances = [r for r in resistances if r > price and r < high]
            if near_resistances:
                # Use the lowest resistance as high
                high = min(near_resistances)
        
        return low, high
    
    def _calculate_position_size(self, signal: Signal, stops: Dict,
                                 risk_assessment: Dict) -> Dict[str, float]:
        """
        Calculate position size (for information only - manual trading)
        """
        current_price = signal.entry_zone_high if signal.direction == 'BUY' else signal.entry_zone_low
        
        position = calculate_position_size(
            portfolio_value=self.portfolio_value,
            entry_price=current_price,
            stop_price=stops['stop_loss'],
            max_risk_pct=Config.MAX_RISK_PER_TRADE,
            use_kelly=False  # Kelly can be enabled later
        )
        
        return position
    
    def _determine_entry_type(self, current_price: float, 
                             zone_low: float, zone_high: float) -> EntryType:
        """
        Determine optimal entry type based on current price vs zone
        """
        if current_price <= zone_high and current_price >= zone_low:
            # Price already in zone - market or limit
            return EntryType.MARKET
        elif current_price < zone_low and zone_low > 0:
            # Price below zone for buy - wait for pullback
            return EntryType.LIMIT
        elif current_price > zone_high:
            # Price above zone for sell - wait for bounce
            return EntryType.LIMIT
        else:
            return EntryType.LIMIT
    
    def _print_risk_output(self, signal: Signal, risk_assessment: Dict,
                          position: Dict):
        """Print formatted risk output"""
        log.info("\n" + "="*60)
        log.info(f"[RISK] {signal.symbol} {signal.timeframe}")
        log.info(f"Risk Level: {risk_assessment.get('risk_level', 'UNKNOWN')}")
        log.info(f"Risk Score: {risk_assessment.get('risk_score', 0):.2f}")
        log.info(f"Signal Quality: {risk_assessment.get('signal_quality', 'MEDIUM')}")
        log.info("-" * 40)
        log.info(f"Entry Zone: {signal.entry_zone_low:.6f} - {signal.entry_zone_high:.6f}")
        log.info(f"Entry Type: {signal.entry_type.value.upper()}")
        log.info(f"Stop Loss: {signal.stop_loss:.6f}")
        log.info(f"Take Profit: {signal.take_profit:.6f}")
        log.info(f"Risk/Reward: {signal.risk_reward_ratio}")
        log.info("-" * 40)
        log.info(f"Position Size: {position.get('position_size', 0):.4f} units")
        log.info(f"Position Value: ${position.get('position_value', 0):.2f}")
        log.info(f"Risk Amount: ${position.get('risk_amount', 0):.2f}")
        log.info("-" * 40)
        if risk_assessment.get('risk_factors'):
            log.info("Risk Factors:")
            for factor in risk_assessment['risk_factors'][:3]:
                log.info(f"  • {factor}")
        log.info("="*60)