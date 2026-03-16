# signal_summary.py - Daily Signal Summary Generator
"""
Generates daily summaries of final signals in human-readable format.
Creates files in /signals/summary/ folder.
"""
import os
import csv
from datetime import datetime, date
from typing import List, Dict, Any, Optional
from pathlib import Path

from logger import log
from signal_model import Signal, SignalStatus

class SignalSummary:
    """
    Generates daily summaries of final signals
    - Creates .txt file with formatted summary
    - Creates .csv file for easy import into spreadsheets
    - Shows only essential info: symbol, direction, SL, TP, grade, probability
    """
    
    def __init__(self, base_path: str = 'signals'):
        self.base_path = Path(base_path)
        self.summary_path = self.base_path / 'summary'
        self._create_directory()
    
    def _create_directory(self):
        """Create summary directory if it doesn't exist"""
        self.summary_path.mkdir(parents=True, exist_ok=True)
        log.debug(f"Summary directory: {self.summary_path}")
    
    def generate_daily_summary(self, signals: List[Signal], summary_date: Optional[date] = None) -> Dict[str, str]:
        """
        Generate daily summary files for final signals
        
        Args:
            signals: List of final signals (status = FINAL)
            summary_date: Date for summary (defaults to today)
        
        Returns:
            Dict with paths to generated files
        """
        if summary_date is None:
            summary_date = date.today()
        
        # Filter only FINAL signals
        final_signals = [s for s in signals if s.status == SignalStatus.FINAL]
        
        if not final_signals:
            log.info(f"No final signals to summarize for {summary_date}")
            return {}
        
        # Generate files
        txt_path = self._generate_txt_summary(final_signals, summary_date)
        csv_path = self._generate_csv_summary(final_signals, summary_date)
        
        log.info(f"Generated signal summaries for {summary_date}:")
        log.info(f"   TXT: {txt_path}")
        log.info(f"   CSV: {csv_path}")
        
        return {
            'txt': str(txt_path),
            'csv': str(csv_path),
            'count': len(final_signals)
        }
    
    def _generate_txt_summary(self, signals: List[Signal], summary_date: date) -> Path:
        """Generate human-readable text summary"""
        filepath = self.summary_path / f"{summary_date.isoformat()}.txt"
        
        with open(filepath, 'w') as f:
            # Header
            f.write("=" * 80 + "\n")
            f.write(f"SIGNAL SUMMARY - {summary_date.isoformat()}\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Total Final Signals: {len(signals)}\n")
            f.write("-" * 80 + "\n\n")
            
            # Group by direction
            buys = [s for s in signals if s.direction == 'BUY']
            sells = [s for s in signals if s.direction == 'SELL']
            
            if buys:
                f.write(f"BUY SIGNALS ({len(buys)}):\n")
                f.write("-" * 40 + "\n")
                for i, s in enumerate(buys, 1):
                    self._write_signal_txt(f, s, i)
                f.write("\n")
            
            if sells:
                f.write(f"SELL SIGNALS ({len(sells)}):\n")
                f.write("-" * 40 + "\n")
                for i, s in enumerate(sells, 1):
                    self._write_signal_txt(f, s, i)
                f.write("\n")
            
            # Summary statistics
            f.write("=" * 80 + "\n")
            f.write("SUMMARY STATISTICS:\n")
            f.write("=" * 80 + "\n")
            f.write(f"Best Grade: {max((s.signal_grade for s in signals), key=lambda g: self._grade_value(g))}\n")
            f.write(f"Highest Probability: {max(s.probability for s in signals):.1%}\n")
            f.write(f"Best RR: {max(s.risk_reward_ratio for s in signals):.2f}\n")
            f.write(f"Average Probability: {sum(s.probability for s in signals)/len(signals):.1%}\n")
            f.write("=" * 80 + "\n")
        
        return filepath
    
    def _write_signal_txt(self, f, signal: Signal, index: int):
        """Write a single signal to text file"""
        f.write(f"{index:2d}. {signal.symbol:10s} ")
        f.write(f"[{signal.signal_grade}] ")
        f.write(f"Prob: {signal.probability:.1%}  ")
        f.write(f"SL: {signal.stop_loss:.6f}  ")
        f.write(f"TP: {signal.take_profit:.6f}  ")
        f.write(f"RR: {signal.risk_reward_ratio:.2f}  ")
        f.write(f"Entry: ~{signal.expected_minutes_to_entry}min\n")
    
    def _generate_csv_summary(self, signals: List[Signal], summary_date: date) -> Path:
        """Generate CSV summary for easy import"""
        filepath = self.summary_path / f"{summary_date.isoformat()}.csv"
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'Symbol', 'Direction', 'Grade', 'Probability', 
                'Stop Loss', 'Take Profit', 'Risk/Reward', 
                'Entry Time (min)', 'Market Regime', 'Volatility'
            ])
            
            # Data rows
            for s in signals:
                writer.writerow([
                    s.symbol,
                    s.direction,
                    s.signal_grade,
                    f"{s.probability:.1%}",
                    f"{s.stop_loss:.6f}",
                    f"{s.take_profit:.6f}",
                    f"{s.risk_reward_ratio:.2f}",
                    s.expected_minutes_to_entry,
                    s.market_regime,
                    s.volatility_state
                ])
        
        return filepath
    
    def _grade_value(self, grade: str) -> float:
        """Convert grade to numeric value for sorting"""
        grade_map = {
            'A': 5.0, 'B+': 4.5, 'B': 4.0, 'B-': 3.5,
            'C+': 3.0, 'C': 2.5, 'C-': 2.0, 'D': 1.0
        }
        return grade_map.get(grade, 0)
    
    def get_latest_summary(self) -> Optional[Dict]:
        """Get the most recent summary file"""
        txt_files = sorted(self.summary_path.glob("*.txt"), reverse=True)
        if not txt_files:
            return None
        
        latest = txt_files[0]
        date_str = latest.stem
        
        return {
            'date': date_str,
            'txt': str(latest),
            'csv': str(self.summary_path / f"{date_str}.csv")
        }
    
    def print_daily_summary(self, signals: List[Signal]):
        """Print a quick summary to console"""
        if not signals:
            return
        
        print("\n" + "="*80)
        print(f" DAILY SIGNAL SUMMARY - {date.today().isoformat()}")
        print("="*80)
        
        # Group by direction
        buys = [s for s in signals if s.direction == 'BUY']
        sells = [s for s in signals if s.direction == 'SELL']
        
        if buys:
            print(f"\n BUY SIGNALS ({len(buys)}):")
            for s in buys:
                print(f"  • {s.symbol:8s} [{s.signal_grade}] {s.probability:.1%}  SL:{s.stop_loss:.6f}  TP:{s.take_profit:.6f}  RR:{s.risk_reward_ratio:.2f}")
        
        if sells:
            print(f"\n SELL SIGNALS ({len(sells)}):")
            for s in sells:
                print(f"  • {s.symbol:8s} [{s.signal_grade}] {s.probability:.1%}  SL:{s.stop_loss:.6f}  TP:{s.take_profit:.6f}  RR:{s.risk_reward_ratio:.2f}")
        
        print("\n" + "="*80)
        print(f" Summary saved to: /signals/summary/{date.today().isoformat()}.txt")
        print("="*80)