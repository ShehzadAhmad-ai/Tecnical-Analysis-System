# trade_outcome_analyzer.py
"""
Automatic Trade Outcome Detection
- Loads previous day's final signals
- Fetches current market data
- Determines if TP or SL was hit
- Updates performance tracker automatically
"""
import json
from datetime import datetime, timedelta, date
from typing import List, Dict, Any, Optional
from pathlib import Path

from config import Config
from logger import log
from data_fetcher import DataFetcher
from performance_tracker import PerformanceTracker, ExitReason, TradeOutcome
from signal_model import Signal

class TradeOutcomeAnalyzer:
    """Automatically analyzes trade outcomes by checking price action"""
    
    def __init__(self, data_fetcher: DataFetcher, performance_tracker: PerformanceTracker):
        self.data_fetcher = data_fetcher
        self.performance_tracker = performance_tracker
        self.lookback_days = 7  # Check last 7 days for expired signals
        
    def analyze_previous_day(self, target_date: Optional[date] = None) -> Dict[str, Any]:
        """
        Analyze all signals from a specific date
        If no date provided, analyzes yesterday
        """
        if target_date is None:
            target_date = date.today() - timedelta(days=1)
        
        log.info(f"ANALYZING trade outcomes for {target_date}")
        
        # Load signals from that date
        signals = self._load_signals_from_date(target_date)
        
        if not signals:
            log.info(f"No signals found for {target_date}")
            return {'status': 'no_signals', 'date': str(target_date)}
        
        results = {
            'date': str(target_date),
            'total_signals': len(signals),
            'wins': 0,
            'losses': 0,
            'pending': 0,
            'expired': 0,
            'details': []
        }
        
        for signal in signals:
            outcome = self._analyze_single_signal(signal, target_date)
            
            if outcome['status'] == 'win':
                results['wins'] += 1
            elif outcome['status'] == 'loss':
                results['losses'] += 1
            elif outcome['status'] == 'pending':
                results['pending'] += 1
            elif outcome['status'] == 'expired':
                results['expired'] += 1

            results['details'].append(outcome)
            
            # Update performance tracker if trade is resolved
            if outcome['status'] in ['win', 'loss', 'expired']:
                self._update_performance_tracker(signal, outcome)
        
        # Generate report
        self._save_analysis_report(results, target_date)
        
        log.info(f"✅ Analysis complete: {results['wins']} wins, {results['losses']} losses, "
                f"{results['pending']} pending, {results['expired']} expired")
        
        return results
    
    def _load_signals_from_date(self, target_date: date) -> List[Signal]:
        """Load all final signals from a specific date"""
        signals = []
        
        # Check final folder
        folders = ['final']
        
        for folder in folders:
            file_path = Path(f'signals/{folder}/{target_date}.json')
            if not file_path.exists():
                continue
            
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    for item in data:
                        try:
                            signal = Signal.from_dict(item)
                            signals.append(signal)
                        except Exception as e:
                            log.error(f"Error parsing signal: {e}")
            except Exception as e:
                log.error(f"Error loading {file_path}: {e}")
        
        return signals
    
    def _analyze_single_signal(self, signal: Signal, signal_date: date) -> Dict[str, Any]:
        """
        Analyze if a signal hit TP or SL by checking price data
        after the signal was generated
        """
        # Calculate the period to check (from signal time to now or max 7 days)
        start_time = signal.timestamp
        end_time = datetime.now()
        max_check_hours = 168  # 7 days
        
        # If signal is older than 7 days, mark as expired
        if (end_time - start_time).total_seconds() > max_check_hours * 3600:
            return {
                'signal_id': f"{signal.symbol}_{signal.timestamp}",
                'symbol': signal.symbol,
                'direction': signal.direction,
                'entry_zone_low': signal.entry_zone_low,
                'entry_zone_high': signal.entry_zone_high,
                'stop_loss': signal.stop_loss,
                'take_profit': signal.take_profit,
                'status': 'expired',
                'reason': 'Signal too old (7+ days)',
                'final_price': None
            }
        
        # Fetch price data from signal time until now
        df = self.data_fetcher.fetch_ohlcv(
            symbol=signal.symbol,
            timeframe=signal.timeframe,
            limit=1000  # Get enough data
        )
        
        if df is None or df.empty:
            return {
                'signal_id': f"{signal.symbol}_{signal.timestamp}",
                'symbol': signal.symbol,
                'direction': signal.direction,
                'entry_zone_low': signal.entry_zone_low,
                'entry_zone_high': signal.entry_zone_high,
                'stop_loss': signal.stop_loss,
                'take_profit': signal.take_profit,
                'status': 'pending',
                'reason': 'No price data available',
                'final_price': None
            }
        
        # Filter data after signal time
        df = df[df.index > signal.timestamp]
        
        if df.empty:
            return {
                'signal_id': f"{signal.symbol}_{signal.timestamp}",
                'symbol': signal.symbol,
                'direction': signal.direction,
                'entry_zone_low': signal.entry_zone_low,
                'entry_zone_high': signal.entry_zone_high,
                'stop_loss': signal.stop_loss,
                'take_profit': signal.take_profit,
                'status': 'pending',
                'reason': 'No price data after signal',
                'final_price': None
            }
        
        # Check if price ever entered the entry zone after signal
        entry_zone_low = signal.entry_zone_low
        entry_zone_high = signal.entry_zone_high
        
        entered_zone = False
        entry_time = None
        entry_price_used = None
        
        for idx, row in df.iterrows():
            if row['low'] <= entry_zone_high and row['high'] >= entry_zone_low:
                entered_zone = True
                entry_time = idx
                # Use the actual entry price (conservative estimate)
                if signal.direction == 'BUY':
                    entry_price_used = max(entry_zone_low, row['low'])
                else:
                    entry_price_used = min(entry_zone_high, row['high'])
                break
        
        if not entered_zone:
            return {
                'signal_id': f"{signal.symbol}_{signal.timestamp}",
                'symbol': signal.symbol,
                'direction': signal.direction,
                'status': 'pending',
                'reason': 'Price never entered zone',
                'entry_zone_low': entry_zone_low,
                'entry_zone_high': entry_zone_high
            }
        
        # Now check TP/SL from the entry time, not signal time
        df_after_entry = df[df.index >= entry_time]
        
        # Check if TP or SL was hit AFTER entry
        if signal.direction == 'BUY':
            hit_tp = (df_after_entry['high'] >= signal.take_profit).any()
            hit_sl = (df_after_entry['low'] <= signal.stop_loss).any()
        else:  # SELL
            hit_tp = (df_after_entry['low'] <= signal.take_profit).any()
            hit_sl = (df_after_entry['high'] >= signal.stop_loss).any()
        
        # Calculate actual time to entry
        actual_minutes_to_entry = (entry_time - signal.timestamp).total_seconds() / 60
        predicted_minutes = signal.expected_minutes_to_entry if hasattr(signal, 'expected_minutes_to_entry') else 0
        
        # Add timing accuracy to result
        timing_accuracy = {
            'predicted_minutes': predicted_minutes,
            'actual_minutes': round(actual_minutes_to_entry, 1),
            'accuracy': max(0, 100 - abs(actual_minutes_to_entry - predicted_minutes) / predicted_minutes * 100) if predicted_minutes > 0 else 0
        }
        
        # Handle TP/SL hits
        if signal.direction == 'BUY':
            if hit_tp:
                # Find when TP was first hit
                hit_idx = df_after_entry[df_after_entry['high'] >= signal.take_profit].index[0]
                return {
                    'signal_id': f"{signal.symbol}_{signal.timestamp}",
                    'symbol': signal.symbol,
                    'direction': signal.direction,
                    'entry_price': entry_price_used,
                    'exit_price': signal.take_profit,
                    'exit_time': hit_idx,
                    'stop_loss': signal.stop_loss,
                    'take_profit': signal.take_profit,
                    'status': 'win',
                    'reason': 'Take Profit hit',
                    'pnl': (signal.take_profit - entry_price_used) * signal.position_size if hasattr(signal, 'position_size') else None,
                    'r_multiple': (signal.take_profit - entry_price_used) / abs(entry_price_used - signal.stop_loss) if abs(entry_price_used - signal.stop_loss) > 0 else 0,
                    'timing_accuracy': timing_accuracy
                }
            elif hit_sl:
                hit_idx = df_after_entry[df_after_entry['low'] <= signal.stop_loss].index[0]
                return {
                    'signal_id': f"{signal.symbol}_{signal.timestamp}",
                    'symbol': signal.symbol,
                    'direction': signal.direction,
                    'entry_price': entry_price_used,
                    'exit_price': signal.stop_loss,
                    'exit_time': hit_idx,
                    'stop_loss': signal.stop_loss,
                    'take_profit': signal.take_profit,
                    'status': 'loss',
                    'reason': 'Stop Loss hit',
                    'pnl': (signal.stop_loss - entry_price_used) * signal.position_size if hasattr(signal, 'position_size') else None,
                    'r_multiple': -1.0,
                    'timing_accuracy': timing_accuracy
                }
        
        else:  # SELL
            if hit_tp:
                hit_idx = df_after_entry[df_after_entry['low'] <= signal.take_profit].index[0]
                return {
                    'signal_id': f"{signal.symbol}_{signal.timestamp}",
                    'symbol': signal.symbol,
                    'direction': signal.direction,
                    'entry_price': entry_price_used,
                    'exit_price': signal.take_profit,
                    'exit_time': hit_idx,
                    'stop_loss': signal.stop_loss,
                    'take_profit': signal.take_profit,
                    'status': 'win',
                    'reason': 'Take Profit hit',
                    'pnl': (entry_price_used - signal.take_profit) * signal.position_size if hasattr(signal, 'position_size') else None,
                    'r_multiple': (entry_price_used - signal.take_profit) / abs(entry_price_used - signal.stop_loss) if abs(entry_price_used - signal.stop_loss) > 0 else 0,
                    'timing_accuracy': timing_accuracy
                }
            elif hit_sl:
                hit_idx = df_after_entry[df_after_entry['high'] >= signal.stop_loss].index[0]
                return {
                    'signal_id': f"{signal.symbol}_{signal.timestamp}",
                    'symbol': signal.symbol,
                    'direction': signal.direction,
                    'entry_price': entry_price_used,
                    'exit_price': signal.stop_loss,
                    'exit_time': hit_idx,
                    'stop_loss': signal.stop_loss,
                    'take_profit': signal.take_profit,
                    'status': 'loss',
                    'reason': 'Stop Loss hit',
                    'pnl': (entry_price_used - signal.stop_loss) * signal.position_size if hasattr(signal, 'position_size') else None,
                    'r_multiple': -1.0,
                    'timing_accuracy': timing_accuracy
                }
        
        # If neither TP nor SL hit, check if still within expected timeframe
        hours_passed = (datetime.now() - signal.timestamp).total_seconds() / 3600
        
        if hours_passed > 24:  # More than 24 hours
            return {
                'signal_id': f"{signal.symbol}_{signal.timestamp}",
                'symbol': signal.symbol,
                'direction': signal.direction,
                'entry_price': entry_price_used,
                'stop_loss': signal.stop_loss,
                'take_profit': signal.take_profit,
                'status': 'expired',
                'reason': 'Time expired (24h)',
                'final_price': float(df['close'].iloc[-1]),
                'pnl': None,
                'timing_accuracy': timing_accuracy
            }
        else:
            return {
                'signal_id': f"{signal.symbol}_{signal.timestamp}",
                'symbol': signal.symbol,
                'direction': signal.direction,
                'entry_price': entry_price_used,
                'stop_loss': signal.stop_loss,
                'take_profit': signal.take_profit,
                'status': 'pending',
                'reason': 'Still active',
                'current_price': float(df['close'].iloc[-1]),
                'hours_passed': round(hours_passed, 1),
                'timing_accuracy': timing_accuracy
            }
    
    def _update_performance_tracker(self, signal: Signal, outcome: Dict[str, Any]):
        """Update performance tracker with trade outcome"""
        # Find the active trade in performance tracker
        signal_id = f"{signal.symbol}_{signal.timestamp.strftime('%Y%m%d_%H%M%S')}"
        
        # Close the trade in performance tracker
        if outcome['status'] == 'win':
            exit_reason = ExitReason.TAKE_PROFIT
        elif outcome['status'] == 'loss':
            exit_reason = ExitReason.STOP_LOSS
        else:
            exit_reason = ExitReason.EXPIRED
        
        self.performance_tracker.close_trade(
            signal_id=signal_id,
            exit_price=outcome.get('exit_price', outcome.get('final_price')),
            exit_reason=exit_reason,
            exit_time=outcome.get('exit_time')
        )
    
    def _save_analysis_report(self, results: Dict[str, Any], target_date: date):
        """Save analysis report to performance folder"""
        report_path = Path(f'signals/performance/daily/{target_date}_analysis.json')
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        log.info(f"Analysis report saved: {report_path}")


class PerformanceReportGenerator:
    """Generates comprehensive performance reports"""
    
    def __init__(self, performance_tracker: PerformanceTracker):
        self.performance_tracker = performance_tracker
    
    def generate_daily_report(self, target_date: date) -> Dict[str, Any]:
        """Generate detailed daily performance report"""
        report = {
            'date': str(target_date),
            'summary': {},
            'by_symbol': {},
            'by_strategy': {},
            'by_regime': {},
            'trades': []
        }
        
        # Get all trades from performance tracker for this date
        all_trades = self.performance_tracker.trades if hasattr(self.performance_tracker, 'trades') else []
        
        # Filter trades closed on this date
        day_trades = [
            t for t in all_trades 
            if hasattr(t, 'exit_time') and t.exit_time and t.exit_time.date() == target_date
        ]
        
        if not day_trades:
            report['summary']['status'] = 'No trades'
            return report
        
        # Calculate metrics
        wins = sum(1 for t in day_trades if hasattr(t, 'outcome') and t.outcome == TradeOutcome.WIN)
        losses = sum(1 for t in day_trades if hasattr(t, 'outcome') and t.outcome == TradeOutcome.LOSS)
        total = len(day_trades)
        
        report['summary'] = {
            'total_trades': total,
            'wins': wins,
            'losses': losses,
            'win_rate': round(wins / total, 3) if total > 0 else 0,
            'total_pnl': round(sum(getattr(t, 'pnl', 0) for t in day_trades), 2),
            'avg_r': round(sum(getattr(t, 'r_multiple', 0) for t in day_trades) / total, 3) if total > 0 else 0,
            'profit_factor': self._calc_profit_factor(day_trades)
        }
        
        # Group by symbol
        for trade in day_trades:
            if not hasattr(trade, 'symbol'):
                continue
                
            if trade.symbol not in report['by_symbol']:
                report['by_symbol'][trade.symbol] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
            
            report['by_symbol'][trade.symbol]['trades'] += 1
            if hasattr(trade, 'outcome') and trade.outcome == TradeOutcome.WIN:
                report['by_symbol'][trade.symbol]['wins'] += 1
            report['by_symbol'][trade.symbol]['pnl'] += getattr(trade, 'pnl', 0)
        
        # Group by strategy
        for trade in day_trades:
            if not hasattr(trade, 'strategy_confirmed'):
                continue
                
            for strategy in trade.strategy_confirmed.split(', '):
                if not strategy:
                    continue
                if strategy not in report['by_strategy']:
                    report['by_strategy'][strategy] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
                
                report['by_strategy'][strategy]['trades'] += 1
                if hasattr(trade, 'outcome') and trade.outcome == TradeOutcome.WIN:
                    report['by_strategy'][strategy]['wins'] += 1
                report['by_strategy'][strategy]['pnl'] += getattr(trade, 'pnl', 0)
        
        # Add individual trades
        report['trades'] = [
            {
                'symbol': getattr(t, 'symbol', 'Unknown'),
                'direction': getattr(t, 'direction', 'Unknown'),
                'entry': getattr(t, 'entry_price', 0),
                'exit': getattr(t, 'exit_price', 0),
                'pnl': getattr(t, 'pnl', 0),
                'r': getattr(t, 'r_multiple', 0),
                'outcome': getattr(t, 'outcome', TradeOutcome.PENDING).value if hasattr(t, 'outcome') else 'Unknown',
                'strategy': getattr(t, 'strategy_confirmed', 'Unknown')
            }
            for t in day_trades
        ]
        
        return report
    
    def _calc_profit_factor(self, trades: List) -> float:
        """Calculate profit factor"""
        gross_profit = sum(getattr(t, 'pnl', 0) for t in trades if getattr(t, 'pnl', 0) > 0)
        gross_loss = abs(sum(getattr(t, 'pnl', 0) for t in trades if getattr(t, 'pnl', 0) < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float('inf')