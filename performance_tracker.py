# performance_tracker.py - PHASE 11: ADVANCED PERFORMANCE TRACKING
"""
Performance Tracking System (Phase 11)
- Records all final signals and their outcomes
- Tracks wins/losses per strategy, regime, symbol
- Generates daily performance reports
- Enables adaptive weights based on historical performance
- Stores data in /signals/performance/ folder
"""
import json
import os
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone, timedelta, date
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path

from config import Config
from logger import log
from signal_model import Signal, SignalStatus

class TradeOutcome(Enum):
    WIN = "WIN"
    LOSS = "LOSS"
    BREAKEVEN = "BREAKEVEN"
    PENDING = "PENDING"
    EXPIRED = "EXPIRED"

class ExitReason(Enum):
    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    TRAILING_STOP = "TRAILING_STOP"
    TIME_EXIT = "TIME_EXIT"
    MANUAL = "MANUAL"
    EXPIRED = "EXPIRED"
    UNKNOWN = "UNKNOWN"

@dataclass
class TradeRecord:
    """Complete trade record from signal to outcome"""
    # Signal identifiers
    signal_id: str
    symbol: str
    timeframe: str
    direction: str
    entry_time: datetime
    exit_time: Optional[datetime] = None
    
    # Entry data
    entry_price: float = 0.0
    entry_zone_low: float = 0.0
    entry_zone_high: float = 0.0
    entry_type: str = "LIMIT"
    
    # Exit data
    exit_price: Optional[float] = None
    exit_reason: ExitReason = ExitReason.UNKNOWN
    
    # Risk data
    stop_loss: float = 0.0
    take_profit: float = 0.0
    risk_reward: float = 0.0
    position_size: float = 0.0
    position_value: float = 0.0
    risk_amount: float = 0.0
    
    # Performance data
    pnl: float = 0.0
    pnl_pct: float = 0.0
    r_multiple: float = 0.0
    outcome: TradeOutcome = TradeOutcome.PENDING
    
    # Scores from each phase
    technical_score: float = 0.0
    mtf_score: float = 0.0
    smart_money_score: float = 0.0
    cross_asset_score: float = 0.0
    funding_oi_score: float = 0.0
    sentiment_score: float = 0.0
    final_probability: float = 0.0
    signal_grade: str = "N/A"
    
    # Strategy info
    strategy_confirmed: str = ""
    market_regime: str = "UNKNOWN"
    volatility_state: str = "NORMAL"
    
    # Timing data
    expected_minutes_to_entry: int = 0
    expected_minutes_to_tp: int = 0
    actual_minutes_to_entry: Optional[int] = None
    actual_minutes_to_exit: Optional[int] = None
    bars_held: Optional[int] = None
    
    # MAE/MFE
    mae: float = 0.0
    mfe: float = 0.0
    
    # Metadata
    warning_flags: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, datetime):
                result[key] = value.isoformat()
            elif isinstance(value, Enum):
                result[key] = value.value
            elif isinstance(value, list):
                result[key] = [str(v) if isinstance(v, Enum) else v for v in value]
            else:
                result[key] = value
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TradeRecord':
        """Create TradeRecord from dictionary"""
        # Handle enum fields
        if 'exit_reason' in data and isinstance(data['exit_reason'], str):
            data['exit_reason'] = ExitReason(data['exit_reason'])
        if 'outcome' in data and isinstance(data['outcome'], str):
            data['outcome'] = TradeOutcome(data['outcome'])
        if 'entry_time' in data and isinstance(data['entry_time'], str):
            data['entry_time'] = datetime.fromisoformat(data['entry_time'])
        if 'exit_time' in data and isinstance(data['exit_time'], str):
            data['exit_time'] = datetime.fromisoformat(data['exit_time'])
        
        return cls(**data)

@dataclass
class DailyPerformance:
    """Performance summary for a single day"""
    date: str
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    breakeven: int = 0
    win_rate: float = 0.0
    total_pnl: float = 0.0
    avg_r: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    
    # By symbol
    symbol_performance: Dict[str, Dict] = field(default_factory=dict)
    
    # By strategy
    strategy_performance: Dict[str, Dict] = field(default_factory=dict)
    
    # By regime
    regime_performance: Dict[str, Dict] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class PerformanceTracker:
    """
    Advanced Performance Tracking System
    - Trades stored in /signals/performance/trades/
    - Daily summaries in /signals/performance/daily/
    - Monthly summaries in /signals/performance/monthly/
    """
    
    def __init__(self, base_path: str = 'signals/performance'):
        self.base_path = Path(base_path)
        self.trades_path = self.base_path / 'trades'
        self.daily_path = self.base_path / 'daily'
        self.monthly_path = self.base_path / 'monthly'
        
        # Create directories
        self._create_directories()
        
        # Active trades (not yet closed)
        self.active_trades: Dict[str, TradeRecord] = {}
        
        # All trades history
        self.trades: List[TradeRecord] = []
        
        # Load existing trades
        self._load_all_trades()
        
        log.info(f"PerformanceTracker initialized")
        log.info(f"  Loaded {len(self.trades)} historical trades")
        log.info(f"  Active trades: {len(self.active_trades)}")
    
    def _create_directories(self):
        """Create all required directories"""
        for path in [self.trades_path, self.daily_path, self.monthly_path]:
            path.mkdir(parents=True, exist_ok=True)
            log.debug(f"Created directory: {path}")
    
    def _load_all_trades(self):
        """Load all historical trades from files"""
        try:
            # Load today's active trades first
            today_file = self.trades_path / f"{date.today().isoformat()}.json"
            if today_file.exists():
                with open(today_file, 'r') as f:
                    today_data = json.load(f)
                    for trade_data in today_data:
                        trade = TradeRecord.from_dict(trade_data)
                        if trade.outcome == TradeOutcome.PENDING:
                            self.active_trades[trade.signal_id] = trade
                        self.trades.append(trade)
            
            # Load all historical trade files
            for file_path in sorted(self.trades_path.glob("*.json")):
                if file_path.name == today_file.name:
                    continue  # Already loaded
                
                with open(file_path, 'r') as f:
                    file_data = json.load(f)
                    for trade_data in file_data:
                        self.trades.append(TradeRecord.from_dict(trade_data))
            
        except Exception as e:
            log.error(f"Error loading trades: {e}")
    
    def record_signal(self, signal: Signal) -> str:
        """
        Record a new final signal as a pending trade
        Returns signal_id for future reference
        """
        try:
            # Generate unique signal ID
            signal_id = f"{signal.symbol}_{signal.timestamp.strftime('%Y%m%d_%H%M%S')}"
            
            # Create trade record
            trade = TradeRecord(
                signal_id=signal_id,
                symbol=signal.symbol,
                timeframe=signal.timeframe,
                direction=signal.direction,
                entry_time=signal.timestamp,
                entry_price=signal.entry_zone_high if signal.direction == 'BUY' else signal.entry_zone_low,
                entry_zone_low=signal.entry_zone_low,
                entry_zone_high=signal.entry_zone_high,
                entry_type=signal.entry_type.value if signal.entry_type else "LIMIT",
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                risk_reward=signal.risk_reward_ratio,
                position_size=signal.position_size,
                position_value=signal.position_value,
                risk_amount=signal.risk_amount,
                technical_score=signal.technical_score,
                mtf_score=signal.mtf_score,
                smart_money_score=signal.smart_money_score,
                cross_asset_score=signal.cross_asset_score,
                funding_oi_score=signal.funding_oi_score,
                sentiment_score=signal.sentiment_score,
                final_probability=signal.probability,
                signal_grade=signal.signal_grade,
                strategy_confirmed=signal.strategy_confirmed,
                market_regime=signal.market_regime,
                volatility_state=signal.volatility_state,
                expected_minutes_to_entry=signal.expected_minutes_to_entry,
                expected_minutes_to_tp=signal.expected_time_to_tp,
                warning_flags=signal.warning_flags.copy()
            )
            
            # Add to active trades
            self.active_trades[signal_id] = trade
            
            # Save to file
            self._save_trades_for_date(trade.entry_time.date())
            
            log.info(f"Recorded signal: {signal_id}")
            return signal_id
            
        except Exception as e:
            log.error(f"Error recording signal: {e}")
            return ""
    
    def close_trade(self, signal_id: str, exit_price: float, 
                    exit_reason: ExitReason, exit_time: Optional[datetime] = None) -> bool:
        """
        Close a trade and record its outcome
        """
        if signal_id not in self.active_trades:
            log.warning(f"Trade {signal_id} not found in active trades")
            return False
        
        try:
            trade = self.active_trades[signal_id]
            
            # Set exit data
            trade.exit_time = exit_time or datetime.now()
            trade.exit_price = exit_price
            trade.exit_reason = exit_reason
            
            # Calculate PnL
            if trade.direction == 'BUY':
                trade.pnl = (exit_price - trade.entry_price) * trade.position_size
                trade.pnl_pct = (exit_price - trade.entry_price) / trade.entry_price
            else:  # SELL
                trade.pnl = (trade.entry_price - exit_price) * trade.position_size
                trade.pnl_pct = (trade.entry_price - exit_price) / trade.entry_price
            
            # Calculate R-multiple
            risk_per_unit = abs(trade.entry_price - trade.stop_loss)
            if risk_per_unit > 0:
                if trade.direction == 'BUY':
                    trade.r_multiple = (exit_price - trade.entry_price) / risk_per_unit
                else:
                    trade.r_multiple = (trade.entry_price - exit_price) / risk_per_unit
            
            # Determine outcome
            if trade.pnl > 0:
                trade.outcome = TradeOutcome.WIN
            elif trade.pnl < 0:
                trade.outcome = TradeOutcome.LOSS
            else:
                trade.outcome = TradeOutcome.BREAKEVEN
            
            # Calculate timing metrics
            if trade.entry_time and trade.exit_time:
                minutes_held = (trade.exit_time - trade.entry_time).total_seconds() / 60
                trade.actual_minutes_to_exit = int(minutes_held)
                
                # Infer timeframe minutes (default 5m)
                tf_minutes = 5
                if trade.timeframe == '15m':
                    tf_minutes = 15
                elif trade.timeframe == '30m':
                    tf_minutes = 30
                elif trade.timeframe == '1h':
                    tf_minutes = 60
                
                trade.bars_held = int(minutes_held / tf_minutes)
            
            # Remove from active
            del self.active_trades[signal_id]
            
            # Add to trades list
            self.trades.append(trade)
            
            # Save to file
            self._save_trades_for_date(trade.entry_time.date())
            
            # Generate daily summary
            self._generate_daily_summary(trade.entry_time.date())
            
            log.info(f"Closed trade {signal_id}: {trade.outcome.value} (PnL: ${trade.pnl:.2f}, R: {trade.r_multiple:.2f})")
            return True
            
        except Exception as e:
            log.error(f"Error closing trade {signal_id}: {e}")
            return False
    
    def _save_trades_for_date(self, trade_date: date):
        """Save all trades for a specific date"""
        try:
            # Get all trades for this date
            date_trades = [
                t for t in self.trades 
                if t.entry_time.date() == trade_date or 
                   (t.exit_time and t.exit_time.date() == trade_date)
            ]
            
            # Add active trades for this date
            for t in self.active_trades.values():
                if t.entry_time.date() == trade_date:
                    date_trades.append(t)
            
            if not date_trades:
                return
            
            # Save to file
            file_path = self.trades_path / f"{trade_date.isoformat()}.json"
            with open(file_path, 'w') as f:
                json.dump([t.to_dict() for t in date_trades], f, indent=2)
            
            log.debug(f"Saved {len(date_trades)} trades to {file_path}")
            
        except Exception as e:
            log.error(f"Error saving trades for {trade_date}: {e}")
    
    def _generate_daily_summary(self, summary_date: date):
        """Generate daily performance summary"""
        try:
            # Get all closed trades for this date
            day_trades = [
                t for t in self.trades 
                if t.exit_time and t.exit_time.date() == summary_date
            ]
            
            if not day_trades:
                return
            
            # Basic stats
            wins = sum(1 for t in day_trades if t.outcome == TradeOutcome.WIN)
            losses = sum(1 for t in day_trades if t.outcome == TradeOutcome.LOSS)
            breakeven = sum(1 for t in day_trades if t.outcome == TradeOutcome.BREAKEVEN)
            total_trades = len(day_trades)
            
            win_rate = wins / total_trades if total_trades > 0 else 0
            total_pnl = sum(t.pnl for t in day_trades)
            avg_r = np.mean([t.r_multiple for t in day_trades]) if day_trades else 0
            
            # Profit factor
            gross_profit = sum(t.pnl for t in day_trades if t.pnl > 0)
            gross_loss = abs(sum(t.pnl for t in day_trades if t.pnl < 0))
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
            
            # Best/worst trades
            best_trade = max((t.pnl for t in day_trades), default=0)
            worst_trade = min((t.pnl for t in day_trades), default=0)
            
            # Performance by symbol
            symbol_perf = {}
            for trade in day_trades:
                if trade.symbol not in symbol_perf:
                    symbol_perf[trade.symbol] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
                
                symbol_perf[trade.symbol]['trades'] += 1
                symbol_perf[trade.symbol]['wins'] += 1 if trade.outcome == TradeOutcome.WIN else 0
                symbol_perf[trade.symbol]['pnl'] += trade.pnl
            
            # Performance by strategy
            strategy_perf = {}
            for trade in day_trades:
                for strategy in trade.strategy_confirmed.split(', '):
                    if not strategy:
                        continue
                    if strategy not in strategy_perf:
                        strategy_perf[strategy] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
                    
                    strategy_perf[strategy]['trades'] += 1
                    strategy_perf[strategy]['wins'] += 1 if trade.outcome == TradeOutcome.WIN else 0
                    strategy_perf[strategy]['pnl'] += trade.pnl
            
            # Performance by regime
            regime_perf = {}
            for trade in day_trades:
                regime = trade.market_regime
                if regime not in regime_perf:
                    regime_perf[regime] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
                
                regime_perf[regime]['trades'] += 1
                regime_perf[regime]['wins'] += 1 if trade.outcome == TradeOutcome.WIN else 0
                regime_perf[regime]['pnl'] += trade.pnl
            
            # Create summary
            summary = DailyPerformance(
                date=summary_date.isoformat(),
                total_trades=total_trades,
                wins=wins,
                losses=losses,
                breakeven=breakeven,
                win_rate=round(win_rate, 3),
                total_pnl=round(total_pnl, 2),
                avg_r=round(avg_r, 3),
                profit_factor=round(profit_factor, 2),
                best_trade=round(best_trade, 2),
                worst_trade=round(worst_trade, 2),
                symbol_performance=symbol_perf,
                strategy_performance=strategy_perf,
                regime_performance=regime_perf
            )
            
            # Save summary
            file_path = self.daily_path / f"{summary_date.isoformat()}.json"
            with open(file_path, 'w') as f:
                json.dump(summary.to_dict(), f, indent=2)
            
            log.info(f"Daily summary saved: {file_path}")
            
            # Update monthly summary
            self._update_monthly_summary(summary_date)
            
        except Exception as e:
            log.error(f"Error generating daily summary: {e}")
    
    def _update_monthly_summary(self, summary_date: date):
        """Update or create monthly performance summary"""
        try:
            month_key = summary_date.strftime('%Y-%m')
            month_start = date(summary_date.year, summary_date.month, 1)
            
            # Get all daily summaries for this month
            month_files = list(self.daily_path.glob(f"{summary_date.year}-{summary_date.month:02d}-*.json"))
            
            if not month_files:
                return
            
            # Aggregate daily data
            total_trades = 0
            total_wins = 0
            total_pnl = 0.0
            all_r_values = []
            
            for file_path in month_files:
                with open(file_path, 'r') as f:
                    daily = json.load(f)
                    total_trades += daily.get('total_trades', 0)
                    total_wins += daily.get('wins', 0)
                    total_pnl += daily.get('total_pnl', 0)
                    # Note: Can't easily aggregate R values without raw trades
            
            # Create monthly summary
            monthly_summary = {
                'month': month_key,
                'total_trades': total_trades,
                'wins': total_wins,
                'win_rate': round(total_wins / total_trades, 3) if total_trades > 0 else 0,
                'total_pnl': round(total_pnl, 2),
                'daily_files': [f.name for f in month_files]
            }
            
            # Save
            file_path = self.monthly_path / f"{month_key}.json"
            with open(file_path, 'w') as f:
                json.dump(monthly_summary, f, indent=2)
            
        except Exception as e:
            log.error(f"Error updating monthly summary: {e}")
    
    def get_strategy_win_rates(self, min_trades: int = 5) -> Dict[str, float]:
        """Get win rates for each strategy (for adaptive weights)"""
        strategy_stats = {}
        
        for trade in self.trades:
            if trade.outcome not in [TradeOutcome.WIN, TradeOutcome.LOSS]:
                continue
            
            for strategy in trade.strategy_confirmed.split(', '):
                if not strategy:
                    continue
                
                if strategy not in strategy_stats:
                    strategy_stats[strategy] = {'wins': 0, 'total': 0}
                
                strategy_stats[strategy]['total'] += 1
                if trade.outcome == TradeOutcome.WIN:
                    strategy_stats[strategy]['wins'] += 1
        
        # Calculate win rates
        win_rates = {}
        for strategy, stats in strategy_stats.items():
            if stats['total'] >= min_trades:
                win_rates[strategy] = stats['wins'] / stats['total']
        
        return win_rates
    
    def get_performance_report(self, days: int = 30) -> Dict[str, Any]:
        """Get comprehensive performance report for last N days"""
        cutoff = datetime.now() - timedelta(days=days)
        
        recent_trades = [
            t for t in self.trades 
            if t.exit_time and t.exit_time > cutoff
        ]
        
        if not recent_trades:
            return {'status': 'No trades in period'}
        
        # Basic stats
        wins = sum(1 for t in recent_trades if t.outcome == TradeOutcome.WIN)
        losses = sum(1 for t in recent_trades if t.outcome == TradeOutcome.LOSS)
        total = len(recent_trades)
        
        # R values
        r_values = [t.r_multiple for t in recent_trades if t.r_multiple != 0]
        
        return {
            'period_days': days,
            'total_trades': total,
            'wins': wins,
            'losses': losses,
            'win_rate': round(wins / total, 3) if total > 0 else 0,
            'avg_r': round(np.mean(r_values), 3) if r_values else 0,
            'total_pnl': round(sum(t.pnl for t in recent_trades), 2),
            'profit_factor': self._calculate_profit_factor(recent_trades),
            'best_strategies': self.get_strategy_win_rates(),
            'by_symbol': self._group_by_symbol(recent_trades),
            'by_regime': self._group_by_regime(recent_trades)
        }
    
    def _calculate_profit_factor(self, trades: List[TradeRecord]) -> float:
        """Calculate profit factor for a list of trades"""
        gross_profit = sum(t.pnl for t in trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in trades if t.pnl < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    def _group_by_symbol(self, trades: List[TradeRecord]) -> Dict[str, Dict]:
        """Group trades by symbol"""
        result = {}
        for trade in trades:
            if trade.symbol not in result:
                result[trade.symbol] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
            
            result[trade.symbol]['trades'] += 1
            if trade.outcome == TradeOutcome.WIN:
                result[trade.symbol]['wins'] += 1
            result[trade.symbol]['pnl'] += trade.pnl
        
        return result
    
    def _group_by_regime(self, trades: List[TradeRecord]) -> Dict[str, Dict]:
        """Group trades by market regime"""
        result = {}
        for trade in trades:
            regime = trade.market_regime
            if regime not in result:
                result[regime] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
            
            result[regime]['trades'] += 1
            if trade.outcome == TradeOutcome.WIN:
                result[regime]['wins'] += 1
            result[regime]['pnl'] += trade.pnl
        
        return result
    
    def get_active_trades(self) -> List[TradeRecord]:
        """Get all active (open) trades"""
        return list(self.active_trades.values())
    
    def cleanup_old_files(self, days: int = 90):
        """Clean up old trade files (optional)"""
        cutoff = datetime.now() - timedelta(days=days)
        
        for file_path in self.trades_path.glob("*.json"):
            try:
                # Extract date from filename
                date_str = file_path.stem
                file_date = datetime.strptime(date_str, '%Y-%m-%d').date()
                
                if datetime.combine(file_date, datetime.min.time()) < cutoff:
                    file_path.unlink()
                    log.debug(f"Deleted old trade file: {file_path}")
            except:
                pass