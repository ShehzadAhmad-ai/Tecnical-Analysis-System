# main.py - COMPLETE SYSTEM with ALL Phases 1-11 (FINAL VERSION)
import time
import json
from datetime import datetime, timezone, timedelta, date
from typing import List, Dict, Any, Optional

# Core modules
from config import Config
from logger import log
from directory_manager import DirectoryManager
from signal_model import Signal, SignalStatus
from cooldown_manager import CooldownManager
from market_regime import MarketRegimeDetector

# Data modules
from data_fetcher import DataFetcher
from technical_analyzer import TechnicalAnalyzer

# Pipeline modules
from technical_pipeline import TechnicalPipeline
from mtf_pipeline import MTFPipeline
from smart_money_pipeline import SmartMoneyPipeline
from light_confirm_pipeline import LightConfirmPipeline
from risk_pipeline import RiskPipeline
from timing_pipeline import TimingPipeline
from final_scoring_pipeline import FinalScoringPipeline
from signal_validator import SignalValidator

# ===== PHASE 11: Performance Tracker =====
from performance_tracker import PerformanceTracker, ExitReason
from trade_outcome_analyzer import TradeOutcomeAnalyzer, PerformanceReportGenerator
from signal_summary import SignalSummary

class TradingSystem:
    """Main trading system controller - ALL PHASES 1-11 INTEGRATED"""
    
    def __init__(self):
        log.info("=" * 60)
        log.info("INITIALIZING TRADING SYSTEM")
        log.info("=" * 60)
        
        # Stage 0: Create directories
        self.dir_manager = DirectoryManager()
        if not self.dir_manager.create_all():
            raise RuntimeError("Failed to create required directories")
        
        # Initialize core components
        self.data_fetcher = DataFetcher()
        self.tech_analyzer = TechnicalAnalyzer()
        self.regime_detector = MarketRegimeDetector()
        self.cooldown_manager = CooldownManager()
        
        # ===== PHASE 2: Technical Pipeline =====
        self.technical_pipeline = TechnicalPipeline()
        
        # ===== PHASE 3: MTF Pipeline =====
        self.mtf_pipeline = MTFPipeline(self.data_fetcher)
        
        # ===== PHASE 4: Smart Money Pipeline =====
        self.smart_money_pipeline = SmartMoneyPipeline()
        
        # ===== PHASE 5: Light Confirm Pipeline =====
        self.light_confirm_pipeline = LightConfirmPipeline()
        
        # ===== PHASE 6: Risk Pipeline =====
        self.risk_pipeline = RiskPipeline(portfolio_value=10000.0)
        
        # ===== PHASE 7: Timing Pipeline =====
        self.timing_pipeline = TimingPipeline()
        
        # ===== PHASE 8: Final Scoring Pipeline =====
        self.final_scoring_pipeline = FinalScoringPipeline()
        
        # ===== PHASE 9: Signal Validator =====
        self.signal_validator = SignalValidator()
        
        # ===== PHASE 11: Performance Tracker =====
        self.performance_tracker = PerformanceTracker()
        self.trade_analyzer = TradeOutcomeAnalyzer(self.data_fetcher, self.performance_tracker)
        self.report_generator = PerformanceReportGenerator(self.performance_tracker)

        # ===== Signal Summary Generator =====
        self.signal_summary = SignalSummary()
        
        # Signal storage
        self.today_raw_signals: List[Signal] = []       # Phase 2
        self.today_confirmed_signals: List[Signal] = [] # Phases 3-7
        self.today_final_signals: List[Signal] = []     # Phases 8-9
        
        self.iteration = 0
        
        # Load past performance and analyze previous day's trades
        self._load_performance()
        self._analyze_previous_trades()
        
        log.info(f"System initialized with {len(Config.TARGET_COINS)} symbols")
        log.info(f"Primary timeframe: {Config.PRIMARY_TIMEFRAME}")
        log.info(f"Trading mode: {Config.TRADING_MODE}")
        log.info("=" * 60)
    
    def _load_performance(self):
        """Load past performance data - Phase 11"""
        log.info("Loading performance data...")
        # Performance tracker already loads data in its __init__
    
    def _analyze_previous_trades(self):
        """Analyze previous day's trades at system startup"""
        log.info("-" * 60)
        log.info("ANALYZING PREVIOUS DAY TRADES")
        log.info("-" * 60)
        
        # Analyze yesterday
        yesterday = date.today() - timedelta(days=1)
        results = self.trade_analyzer.analyze_previous_day(yesterday)
        
        # Generate report
        report = self.report_generator.generate_daily_report(yesterday)
        
        # Display summary
        if report['summary'].get('status') != 'No trades':
            log.info(f"PERFORMANCE SUMMARY for {yesterday}:")
            log.info(f"  Total Trades: {report['summary']['total_trades']}")
            log.info(f"  Win Rate: {report['summary']['win_rate']:.1%}")
            log.info(f"  Total PnL: ${report['summary']['total_pnl']:.2f}")
            log.info(f"  Avg R: {report['summary']['avg_r']:.2f}")
            log.info(f"  Profit Factor: {report['summary']['profit_factor']:.2f}")
            
            # Best strategies
            if report['by_strategy']:
                log.info(f"  Best Strategies:")
                sorted_strategies = sorted(
                    report['by_strategy'].items(),
                    key=lambda x: x[1]['win_rate'],
                    reverse=True
                )[:3]
                for strategy, stats in sorted_strategies:
                    log.info(f"    * {strategy}: {stats['wins']}/{stats['trades']} "
                            f"({stats['wins']/stats['trades']:.1%})")
        else:
            log.info(f"No trades found for {yesterday}")
        
        log.info("-" * 60)
    
    def _fetch_order_book(self, symbol: str) -> Optional[Dict]:
        """Fetch order book data if enabled"""
        if not Config.ENABLE_MARKET_MAKER_ANALYSIS:
            return None
            
        try:
            order_book = self.data_fetcher.fetch_order_book(symbol, limit=20)
            if order_book is None:
                log.debug(f"Order book unavailable for {symbol}, using OHLCV proxy")
                return None
            return order_book
        except Exception as e:
            log.debug(f"Order book fetch failed for {symbol}: {e}")
            return None
    
    def _safe_process_symbol(self, symbol: str) -> Optional[Signal]:
        """
        Safely process a single symbol through ALL phases 1-11
        Returns FINAL validated signal or None
        """
        try:
            # ===== PHASE 1: DATA FETCHING =====
            df = self.data_fetcher.fetch_ohlcv(
                symbol, 
                Config.PRIMARY_TIMEFRAME, 
                limit=Config.LOOKBACK_PERIOD
            )
            
            # Data validation
            if df is None or df.empty:
                log.warning(f"No data for {symbol}")
                return None
            
            if len(df) < Config.MIN_CANDLES_REQUIRED:
                log.warning(f"Insufficient candles for {symbol}: {len(df)} < {Config.MIN_CANDLES_REQUIRED}")
                return None
            
            # Clean data
            df = df.dropna()
            
            # Calculate basic indicators
            df = self.tech_analyzer.calculate_all_indicators(df, symbol)
            
            # Detect market regime
            regime = self.regime_detector.detect_regime(df)
            
            # ===== PHASE 2: TECHNICAL ANALYSIS =====
            technical_result = self.technical_pipeline.analyze(
                df, 
                symbol, 
                Config.PRIMARY_TIMEFRAME, 
                regime
            )
            
            if not technical_result:
                log.debug(f"{symbol}: No technical signal")
                return None
            
            # Create signal with technical data
            signal = Signal(
                symbol=symbol,
                timeframe=Config.PRIMARY_TIMEFRAME,
                direction=technical_result['direction'],
                technical_score=technical_result['technical_score'],
                technical_reasons=technical_result['technical_reasons'],
                strategy_confirmed=", ".join(technical_result['strategy_confirmed'][:3]),
                entry_zone_low=technical_result['entry_zone_low'],
                entry_zone_high=technical_result['entry_zone_high'],
                stop_loss=technical_result['stop_loss'],
                take_profit=technical_result['take_profit'],
                risk_reward_ratio=technical_result['risk_reward_ratio'],
                volatility_state=technical_result['volatility_state'],
                market_regime=technical_result['market_regime'],
                status=SignalStatus.TECHNICAL_PASSED
            )
            
            log.info(f"[TECHNICAL PASS] {symbol} - Score: {technical_result['technical_score']:.2f}")
            
            # Store raw signal
            self.today_raw_signals.append(signal)


            # Check cooldown
            cooldown_ok, cooldown_msg = self.cooldown_manager.can_trade(symbol, signal.direction)
            if not cooldown_ok:
                log.debug(f"{symbol}: {cooldown_msg}")
                return None
            
            # ===== PHASE 3: MTF CONFIRMATION =====
            signal = self.mtf_pipeline.confirm(signal, df)
            
            if not signal:
                log.debug(f"{symbol}: Failed MTF confirmation")
                return None
            
            log.info(f"[MTF PASS] {symbol} - MTF Score: {signal.mtf_score:.2f}")
            
            # ===== PHASE 4: SMART MONEY CONFIRMATION =====
            order_book = self._fetch_order_book(symbol) if Config.ENABLE_MARKET_MAKER_ANALYSIS else None
            signal = self.smart_money_pipeline.confirm(signal, df, order_book)
            
            if not signal:
                log.debug(f"{symbol}: Failed smart money confirmation")
                return None
            
            log.info(f"[SMART MONEY PASS] {symbol} - Score: {signal.smart_money_score:.2f}")
            
            # ===== PHASE 5: LIGHT CONFIRMATIONS =====
            signal = self.light_confirm_pipeline.confirm(signal, df)
            
            if not signal:
                log.debug(f"{symbol}: Failed light confirm")
                return None
            
            log.info(f"[LIGHT CONFIRM PASS] {symbol} - Score: {signal.final_score:.2f}")
            
            # ===== PHASE 6: RISK MANAGEMENT =====
            signal = self.risk_pipeline.process_signal(
                signal, 
                df, 
                regime, 
                structure_data=technical_result.get('structure_data', {}),
                sr_data=technical_result.get('sr_data', {})
            )
            
            if not signal:
                log.debug(f"{symbol}: Failed risk management")
                return None
            
            log.info(f"[RISK PASS] {symbol} - RR: {signal.risk_reward_ratio:.2f}")
            
            # ===== PHASE 7: TIMING PREDICTION =====
            signal = self.timing_pipeline.process_signal(signal, df)
            
            if not signal:
                log.debug(f"{symbol}: Failed timing prediction")
                return None
            
            log.info(f"[TIMING PASS] {symbol} - Entry in ~{signal.expected_minutes_to_entry} min")
            
            # ===== PHASE 8: FINAL SCORING =====
            signal = self.final_scoring_pipeline.process_signal(signal)
            
            if not signal:
                log.debug(f"{symbol}: Failed final scoring")
                return None
            
            log.info(f"[FINAL SCORE] {symbol} - Grade: {signal.signal_grade} - Prob: {signal.probability:.1%}")
            
            # ===== PHASE 9: FINAL VALIDATION =====
            validation_result = self.signal_validator.validate_final_signal(signal, df, regime)
            
            if not validation_result.is_valid:
                log.debug(f"{symbol}: Validation failed - {validation_result.reason}")
                return None
            
            # Add validation warnings and suggestions
            signal.warning_flags.extend(validation_result.warnings)
            signal.confirmation_reasons.extend(validation_result.suggestions[:2])
            signal.status = SignalStatus.FINAL
            
            log.info(f"[VALIDATION PASS] {symbol} - All checks passed")
            
            # ===== PHASE 11: RECORD SIGNAL IN PERFORMANCE TRACKER =====
            if Config.ENABLE_PERFORMANCE_TRACKING:
                signal_id = self.performance_tracker.record_signal(signal)
                # Store signal_id in signal metadata for later reference
                if not hasattr(signal, 'metadata'):
                    signal.metadata = {}
                signal.metadata['signal_id'] = signal_id
                log.debug(f"Recorded signal {signal_id} in performance tracker")
            
            # Store confirmed signal (Phases 3-7 passed)
            self.today_confirmed_signals.append(signal)
            
            # Register cooldown for successful signal
            self.cooldown_manager.register_signal(symbol, signal.direction)
            
            # Store final signal
            self.today_final_signals.append(signal)
            
            return signal
            
        except Exception as e:
            log.error(f"Error processing {symbol}: {e}", exc_info=True)
            return None
    
    def close_trade(self, symbol: str, direction: str, exit_price: float, exit_reason: str) -> bool:
        """
        Manually close a trade and record performance
        Call this method when you manually exit a trade
        """
        if not Config.ENABLE_PERFORMANCE_TRACKING:
            log.warning("Performance tracking disabled")
            return False
        
        # Find the most recent final signal for this symbol/direction
        for signal in reversed(self.today_final_signals):
            if signal.symbol == symbol and signal.direction == direction:
                if hasattr(signal, 'metadata') and 'signal_id' in signal.metadata:
                    success = self.performance_tracker.close_trade(
                        signal_id=signal.metadata['signal_id'],
                        exit_price=exit_price,
                        exit_reason=ExitReason[exit_reason]
                    )
                    if success:
                        log.info(f"Trade closed: {symbol} {direction} @ ${exit_price:.2f}")
                    return success
        
        log.warning(f"No active trade found for {symbol} {direction}")
        return False
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get current performance summary"""
        if not Config.ENABLE_PERFORMANCE_TRACKING:
            return {'status': 'Performance tracking disabled'}
        
        return self.performance_tracker.get_performance_report(days=30)
    
    def run_once(self) -> List[Signal]:
        """Run one iteration of the system"""
        self.iteration += 1
        log.info(f"\n{'='*60}")
        log.info(f"Iteration {self.iteration} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log.info(f"{'='*60}")
        
        # ===== CHECK PREVIOUS DAY SIGNALS =====
        yesterday = date.today() - timedelta(days=1)
        log.info("-" * 60)
        log.info("ANALYZING PREVIOUS DAY TRADES")
        log.info("-" * 60)
        
        try:
            analysis = self.trade_analyzer.analyze_previous_day(yesterday)
            
            # SAFE ACCESS - Check if dictionary has required keys
            if isinstance(analysis, dict):
                analyzed = analysis.get('analyzed', 0)
                wins = analysis.get('wins', 0)
                losses = analysis.get('losses', 0)
                
                if analyzed > 0:
                    log.info(f"Previous day results: {wins} wins, {losses} losses")
                    win_rate = wins / analyzed if analyzed > 0 else 0
                    log.info(f"Win rate: {win_rate:.1%}")
                    
                    # Also show PnL if available
                    if 'total_pnl' in analysis:
                        log.info(f"Total PnL: ${analysis['total_pnl']:.2f}")
                else:
                    log.info(f"No trades found for {yesterday}")
            else:
                log.info(f"Unexpected analysis result for {yesterday}")
        except Exception as e:
            log.error(f"Error analyzing previous day trades: {e}")
        
        # Clear today's signals (keep only current iteration)
        self.today_raw_signals = []
        self.today_confirmed_signals = []
        self.today_final_signals = []
        
        final_signals_this_run = []
        
        for symbol in Config.TARGET_COINS:
            # Process each symbol safely
            signal = self._safe_process_symbol(symbol)
            
            if signal:
                final_signals_this_run.append(signal)
        
        # Save signals to appropriate folders
        self._save_raw_signals()
        self._save_confirmed_signals()
        self._save_final_signals()
        
        # ===== GENERATE DAILY SUMMARY =====
        if final_signals_this_run:              
            self.signal_summary.generate_daily_summary(final_signals_this_run)  
            self.signal_summary.print_daily_summary(final_signals_this_run)     
    
        return final_signals_this_run
    
    def _save_raw_signals(self):
        """Save Phase 2 signals to /signals/raw/"""
        try:
            filepath = self.dir_manager.get_today_file('raw')
            signals_dict = [s.to_dict() for s in self.today_raw_signals]
            
            if not signals_dict:
                return
            
            # Load existing
            try:
                with open(filepath, 'r') as f:
                    existing = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                existing = []
            
            # Merge
            all_signals = existing + signals_dict
            seen = {}
            for s in all_signals:
                key = f"{s['symbol']}_{s.get('direction', 'HOLD')}_{s.get('timestamp', '')}"
                if key not in seen:
                    seen[key] = s
            
            with open(filepath, 'w') as f:
                json.dump(list(seen.values()), f, indent=2)
            
            log.info(f"Saved {len(signals_dict)} raw signals to {filepath}")
            
        except Exception as e:
            log.error(f"Failed to save raw signals: {e}")
    
    def _save_confirmed_signals(self):
        """Save Phases 3-7 signals to /signals/confirmed/"""
        try:
            filepath = self.dir_manager.get_today_file('confirmed')
            signals_dict = [s.to_dict() for s in self.today_confirmed_signals]
            
            if not signals_dict:
                return
            
            # Load existing
            try:
                with open(filepath, 'r') as f:
                    existing = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                existing = []
            
            # Merge
            all_signals = existing + signals_dict
            seen = {}
            for s in all_signals:
                key = f"{s['symbol']}_{s.get('direction', 'HOLD')}_{s.get('timestamp', '')}"
                if key not in seen:
                    seen[key] = s
            
            with open(filepath, 'w') as f:
                json.dump(list(seen.values()), f, indent=2)
            
            log.info(f"Saved {len(signals_dict)} confirmed signals to {filepath}")
            
        except Exception as e:
            log.error(f"Failed to save confirmed signals: {e}")
    
    def _save_final_signals(self):
        """Save Phases 8-9 FINAL signals to /signals/final/"""
        try:
            filepath = self.dir_manager.get_today_file('final')
            signals_dict = [s.to_dict() for s in self.today_final_signals if s.status == SignalStatus.FINAL]
            
            if not signals_dict:
                return
            
            # Load existing
            try:
                with open(filepath, 'r') as f:
                    existing = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                existing = []
            
            # Merge
            all_signals = existing + signals_dict
            seen = {}
            for s in all_signals:
                key = f"{s['symbol']}_{s.get('direction', 'HOLD')}_{s.get('timestamp', '')}"
                if key not in seen:
                    seen[key] = s
            
            with open(filepath, 'w') as f:
                json.dump(list(seen.values()), f, indent=2)
            
            log.info(f"Saved {len(signals_dict)} FINAL signals to {filepath}")
            
        except Exception as e:
            log.error(f"Failed to save final signals: {e}")
    
    def run_forever(self):
        """Main loop"""
        log.info("\n" + "="*60)
        log.info("STARTING MAIN LOOP")
        log.info("="*60)
        
        try:
            while True:
                # Run one iteration
                signals = self.run_once()
                
                # Display summary
                if signals:
                    log.info(f"\n[SIGNALS] Generated: {len(signals)}")
                    for s in signals:
                        log.info(f"  * {s.symbol} - {s.direction} "
                                f"[{s.signal_grade}] "
                                f"(Tech: {s.technical_score:.2f}, "
                                f"MTF: {s.mtf_score:.2f}, "
                                f"Smart: {s.smart_money_score:.2f}, "
                                f"Final: {s.probability:.1%}) - "
                                f"Regime: {s.market_regime} - "
                                f"RR: {s.risk_reward_ratio:.2f} - "
                                f"Size: {s.position_size:.4f} units - "
                                f"Entry: ~{s.expected_minutes_to_entry} min")
                        
                        # Show warnings if any
                        if s.warning_flags:
                            log.info(f"     Warnings: {', '.join(s.warning_flags[:2])}")
                else:
                    log.info("\n[SIGNALS] No signals this iteration")
                
                # Sleep before next iteration
                sleep_time = 60  # 1 minute default
                log.info(f"\n[SLEEP] {sleep_time} seconds...")
                time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            log.info("\n\n" + "="*60)
            log.info("SYSTEM SHUTDOWN BY USER")
            log.info("="*60)
            
            # ===== PHASE 11: GENERATE PERFORMANCE REPORT =====
            if Config.ENABLE_PERFORMANCE_TRACKING:
                try:
                    report = self.performance_tracker.get_performance_report(days=30)
                    log.info("PERFORMANCE REPORT (Last 30 days):")
                    log.info(f"  Win Rate: {report.get('win_rate', 0):.1%}")
                    log.info(f"  Total PnL: ${report.get('total_pnl', 0):.2f}")
                    log.info(f"  Avg R: {report.get('avg_r', 0):.2f}")
                    log.info(f"  Profit Factor: {report.get('profit_factor', 0):.2f}")
                    
                    # Show best strategies
                    if 'best_strategies' in report:
                        log.info("  Best Strategies:")
                        for strategy, wr in list(report['best_strategies'].items())[:3]:
                            log.info(f"    * {strategy}: {wr:.1%}")
                except Exception as e:
                    log.error(f"Error generating performance report: {e}")
            
            # Final stats
            log.info("\nSYSTEM STATISTICS:")
            log.info(f"  Total iterations: {self.iteration}")
            log.info(f"  Raw signals: {len(self.today_raw_signals)}")
            log.info(f"  Confirmed signals: {len(self.today_confirmed_signals)}")
            log.info(f"  Final signals: {len(self.today_final_signals)}")
            
            # Active trades
            if Config.ENABLE_PERFORMANCE_TRACKING:
                active = self.performance_tracker.get_active_trades()
                if active:
                    log.info(f"  Active trades: {len(active)}")
                    for trade in active[:3]:  # Show first 3
                        log.info(f"    * {trade.symbol} {trade.direction} @ ${trade.entry_price:.2f}")
            
            log.info("="*60)
            
        except Exception as e:
            log.critical(f"FATAL ERROR: {e}", exc_info=True)
            raise

if __name__ == "__main__":
    system = TradingSystem()
    system.run_forever()