# 🚀 ADVANCED CRYPTO TRADING SIGNAL SYSTEM
## Complete 11-Phase Institutional-Grade Trading System

---

## 📋 TABLE OF CONTENTS
1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [Phases Explained](#phases-explained)
4. [Installation](#installation)
5. [Configuration](#configuration)
6. [File Structure](#file-structure)
7. [How It Works](#how-it-works)
8. [Output Examples](#output-examples)
9. [Performance Tracking](#performance-tracking)
10. [Troubleshooting](#troubleshooting)
11. [Audit Checklist](#audit-checklist)

---

## SYSTEM OVERVIEW

This is a **professional-grade, multi-stage trading signal generator** designed for manual trading. It processes market data through 11 distinct phases, each adding layers of confirmation before producing a final, validated trading signal.

### 🎯 Core Philosophy
- **Technical Analysis is KING** - All other modules are confirmations
- **Manual Trading Only** - No auto-execution, you make the final decision
- **Never Crash** - Every component has error handling and fallbacks
- **Full Visibility** - See exactly why each signal passes or fails
- **Self-Learning** - Tracks performance to improve over time

### ⚡ Key Features
- ✅ 8+ core trading strategies (EMA, RSI, MACD, Bollinger, Volume, S/R, Smart Money, Patterns)
- ✅ Multi-timeframe confirmation (5m, 15m, 1h, 4h)
- ✅ Smart Money Concepts (Order Blocks, FVGs, Liquidity, CVD)
- ✅ Market Regime Detection (Hurst, DFA, Markov, Volatility regimes)
- ✅ Dynamic Risk Management (Kelly Criterion, Portfolio Heat)
- ✅ Entry Timing Prediction (candles/minutes to entry/TP)
- ✅ Performance Tracking (win rates, profit factor, Sharpe ratio)
- ✅ Complete JSON logging at every stage

---

## ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 0: INITIALIZATION                    │
│         config.py, logger.py, directory_manager.py              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 1: DATA + REGIME                      │
│         data_fetcher.py, market_regime.py                       │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 2: TECHNICAL                          │
│    technical_pipeline.py, strategies.py, technical_analyzer.py  │
│    market_structure.py, price_action.py, enhanced_patterns.py   │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 3: MTF CONFIRMATION                    │
│         mtf_pipeline.py, multi_timeframe.py                      │
│         high_timeframe_confirmer.py                              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 4: SMART MONEY                         │
│    smart_money_pipeline.py, liquidity.py, orderflow.py           │
│    microstructure.py, market_maker_model.py                      │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 5: LIGHT CONFIRMATIONS                 │
│    light_confirm_pipeline.py, cross_asset_engine.py              │
│    funding_oi_engine.py, sentiment.py, correlation_analyzer.py   │
│    volume_analyzer.py                                             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 6: RISK MANAGEMENT                      │
│         risk_pipeline.py, risk_manager.py                        │
│         enhanced_risk_manager.py                                 │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 7: TIMING PREDICTION                    │
│         timing_pipeline.py, entry_timing_predictor.py            │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 8: FINAL SCORING                       │
│         final_scoring_pipeline.py                                │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 9: FINAL VALIDATION                     │
│         signal_validator.py                                      │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 10: MANUAL OUTPUT                      │
│         main.py (display)                                        │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PHASE 11: PERFORMANCE TRACKING                │
│         performance_tracker.py                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## PHASES EXPLAINED

### PHASE 0: SYSTEM INITIALIZATION
**Files:** `config.py`, `logger.py`, `directory_manager.py`, `signal_model.py`

Sets up the entire system:
- Creates folder structure (`/signals/raw`, `/signals/confirmed`, `/signals/final`, `/signals/performance`, `/logs`)
- Initializes logging with rotation (10MB files, 5 backups)
- Loads configuration from `.env` and `config.py`
- Prepares the unified `Signal` object that flows through all phases

### PHASE 1: DATA FETCHING + MARKET REGIME
**Files:** `data_fetcher.py`, `market_regime.py`

- Fetches OHLCV data from Binance (with caching and retry logic)
- Detects market regime using multiple algorithms:
  - **Hurst Exponent** - Determines if market is trending (>0.5) or mean-reverting (<0.5)
  - **DFA (Detrended Fluctuation Analysis)** - Scaling exponent for long-range correlations
  - **Markov Regime Detection** - Identifies high/low volatility states
  - **Volatility Regime** - Classifies as EXTREME_LOW, LOW, NORMAL, HIGH, EXTREME_HIGH
  - **Bollinger/Keltner Squeeze** - Detects consolidation before breakouts
- Output: Market regime (BULL_TREND, BEAR_TREND, RANGING, VOLATILE)

### PHASE 2: TECHNICAL ANALYSIS (The Engine)
**Files:** `technical_pipeline.py`, `strategies.py`, `technical_analyzer.py`, `market_structure.py`, `price_action.py`, `enhanced_patterns.py`, `dynamic_indicators.py`

This is the heart of the system. It runs 8+ core strategies:

| Strategy | Logic |
|----------|-------|
| **EMA Trend** | Price > EMA8 > EMA21 > EMA50 (bull) or inverse (bear) |
| **RSI Momentum** | Oversold (<30) with bullish divergence / Overbought (>70) with bearish divergence |
| **MACD Crossover** | Histogram turns positive/negative with acceleration |
| **Bollinger Bands** | Squeeze detection + mean reversion at bands |
| **Volume Spike** | Volume > 2x average with price confirmation |
| **Support/Resistance** | Price at S/R levels with confirmation |
| **Smart Money** | Order blocks, FVGs, market structure breaks |
| **Pattern Recognition** | 23+ candlestick & harmonic patterns |

**Technical Features:**
- 23+ technical indicators calculated
- Harmonic patterns (Gartley, Bat, Crab, Butterfly, Cypher, Shark)
- Structure patterns (Head & Shoulders, Double Tops/Bottoms, Wedges, Triangles)
- Candlestick patterns (Engulfing, Hammer, Shooting Star, Morning/Evening Star)

### PHASE 3: MULTI-TIMEFRAME CONFIRMATION
**Files:** `mtf_pipeline.py`, `multi_timeframe.py`, `high_timeframe_confirmer.py`

Confirms signals across higher timeframes:
- Analyzes 15m, 1h, 4h, 1d timeframes
- Calculates:
  - **Stacking Score** - How well timeframes align
  - **Hierarchy Score** - Higher timeframes weighted more
  - **Divergence Score** - Bullish/bearish divergence between TFs
  - **Fractal Alignment** - Pattern similarity across timeframes
- Filters signals below `MTF_MIN_SCORE` (default 0.60)

### PHASE 4: SMART MONEY CONCEPTS
**Files:** `smart_money_pipeline.py`, `liquidity.py`, `orderflow.py`, `microstructure.py`, `market_maker_model.py`

Institutional-grade analysis:

**Liquidity Analysis:**
- Equal Highs/Lows detection (resting liquidity)
- Stop hunt probability (extreme wicks + reversal)
- Liquidity voids (gaps in volume)
- Inducement detection (false breakouts)
- Sweep failures

**Order Flow:**
- CVD (Cumulative Volume Delta) divergence
- Volume delta imbalance
- Absorption detection (large volume, small body)
- Exhaustion volume (volume spike + reversal)
- Iceberg order proxy

**Microstructure:**
- Order blocks with strength scoring
- Fair Value Gaps (FVGs) with fill tracking
- Break of Structure (BOS)
- Change of Character (CHOCH)

**Market Maker:**
- Order book analysis (when available)
- Bid/ask imbalance
- Large orders detection
- Options flow proxy (put/call ratio, gamma exposure)

### PHASE 5: LIGHT CONFIRMATIONS
**Files:** `light_confirm_pipeline.py`, `cross_asset_engine.py`, `funding_oi_engine.py`, `sentiment.py`, `correlation_analyzer.py`, `volume_analyzer.py`

Low-weight confirmations (each 10-15%):
- **Cross-Asset Correlation** - BTC/ETH correlation, sector rotation
- **Funding Rates & Open Interest** - Market bias from futures
- **Sentiment** - Fear & Greed Index (free API)
- **BTC Dominance** - Altcoin season detection
- **Advanced Volume Analysis** - Volume profile, VWAP position

### PHASE 6: RISK MANAGEMENT
**Files:** `risk_pipeline.py`, `risk_manager.py`, `enhanced_risk_manager.py`

Dynamic stop loss and take profit calculation:
- **Structure-based stops** - Below/above order blocks, swing points
- **ATR-adjusted** - Volatility-based distance
- **Signal quality multipliers** - Higher quality = tighter stops
- **Kelly Criterion** - Optimal position sizing
- **Portfolio Heat** - Risk of ruin, correlation risk, concentration risk
- **Trade Protection Plans** - Trailing stops, partial TPs, breakeven triggers

### PHASE 7: TIMING PREDICTION
**Files:** `timing_pipeline.py`, `entry_timing_predictor.py`

Predicts when entry and TP will occur:
- **Velocity-based** - How fast price is moving
- **ATR-based** - Candles needed to cover distance
- **Pattern-based** - Historical pattern recognition
- **Regime-based** - Volatility regime multipliers
- **Ensemble model** - Weighted combination of all methods

Output:
- `expected_candles_to_entry`
- `expected_minutes_to_entry`
- `expected_time_to_tp`
- Confidence levels (VERY_HIGH, HIGH, MODERATE, LOW, VERY_LOW)

### PHASE 8: FINAL SCORING
**Files:** `final_scoring_pipeline.py`

Combines all phase scores into final probability:
- Weighted ensemble with configurable weights (defaults below)
- Bayesian adjustment based on historical performance
- Confidence calibration
- Grade assignment (A, B+, B, B-, C+, C, C-, D)

**Default Weights:**
| Component | Weight |
|-----------|--------|
| Technical | 25% |
| MTF | 20% |
| Smart Money | 20% |
| Light Confirm | 15% |
| Risk | 10% |
| Timing | 10% |

### PHASE 9: FINAL VALIDATION
**Files:** `signal_validator.py`

Last safety checks before output:
- Probability ≥ `FINAL_MIN_PROBABILITY` (default 0.65)
- Risk/Reward ≥ `MIN_RISK_REWARD` (default 1.5)
- Entry zone logic (low < high, not too wide)
- Stop loss logic (BUY: SL < entry, SELL: SL > entry)
- Take profit logic (BUY: TP > entry, SELL: TP < entry)
- Duplicate signal prevention (cooldown period)
- Signal expiry (max age 120 minutes)
- Time filter (optimal trading hours)
- Market regime compatibility
- Volatility compatibility

### PHASE 10: MANUAL OUTPUT
**Files:** `main.py` (display)

Signals are displayed with:
- Symbol & direction
- Final grade (A, B, C, D)
- Entry zone
- Stop loss & take profit
- Risk/Reward ratio
- Expected time to entry
- Warnings (if any)
- Suggestions

### PHASE 11: PERFORMANCE TRACKING
**Files:** `performance_tracker.py`

Tracks all trades and generates reports:
- Daily summaries in `/signals/performance/daily/`
- Monthly summaries in `/signals/performance/monthly/`
- Individual trades in `/signals/performance/trades/`
- Win rates per strategy
- Profit factor, Sharpe ratio, Sortino ratio
- Kelly fraction, risk of ruin
- Edge decay analysis

---

## INSTALLATION

### Prerequisites
- Python 3.9+
- Binance API key (optional - for futures data)
- Windows/Linux/Mac

### Step 1: Clone & Setup
```bash
git clone <your-repo>
cd crypto-signals-generator
python -m venv mvenv
# Windows:
mvenv\Scripts\activate
# Linux/Mac:
source mvenv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements_ml.txt
```

### Step 3: Configure Environment
Create `.env` file:
```bash
# Copy example and edit
cp .env.example .env
```

Minimum required settings:
```bash
# Debugging
DEBUG=true

# Exchange (no API keys needed for public data)
BINANCE_API_TYPE=spot
BINANCE_USE_TESTNET=false
```

### Step 4: Verify Installation
```bash
python import_check.py
```
Should show: `All checks passed. You should be able to run the system.`

### Step 5: Run the System
```bash
python main.py
```

---

## CONFIGURATION

All settings are in `config.py` and can be overridden via `.env`.

### Critical Thresholds

| Setting | Default | Description |
|---------|---------|-------------|
| `TECHNICAL_MIN_SCORE` | 0.65 | Minimum technical score to pass Phase 2 |
| `MTF_MIN_SCORE` | 0.60 | Minimum MTF score to pass Phase 3 |
| `SMART_MONEY_MIN_SCORE` | 0.55 | Minimum smart money score to pass Phase 4 |
| `MIN_RISK_REWARD` | 1.5 | Minimum risk/reward ratio |
| `FINAL_MIN_PROBABILITY` | 0.65 | Minimum final probability to pass Phase 9 |
| `SYMBOL_COOLDOWN_MINUTES` | 60 | Minutes between signals for same symbol |

### Weight Configuration

**Phase 8 Final Scoring Weights** (must sum to 1.0):
```python
FINAL_WEIGHT_TECHNICAL = 0.25
FINAL_WEIGHT_MTF = 0.20
FINAL_WEIGHT_SMART_MONEY = 0.20
FINAL_WEIGHT_LIGHT_CONFIRM = 0.15
FINAL_WEIGHT_RISK = 0.10
FINAL_WEIGHT_TIMING = 0.10
```

### Module Toggles
You can disable any module:
```python
ENABLE_LIQUIDITY_ANALYSIS = True
ENABLE_ORDERFLOW_ANALYSIS = True
ENABLE_CROSS_ASSET = True
# etc.
```

---

## FILE STRUCTURE

```
project_root/
│
├── main.py                          # Main entry point
├── config.py                         # Master configuration
├── logger.py                          # Logging system
├── directory_manager.py               # Folder management
├── signal_model.py                     # Unified signal object
├── cooldown_manager.py                 # Prevents signal spam
├── requirements_ml.txt                 # Dependencies
├── .env                                 # Environment variables
│
├── 📁 signals/                          # Auto-generated
│   ├── 📁 raw/                          # Phase 2 signals
│   ├── 📁 confirmed/                     # Phases 3-7 signals
│   ├── 📁 final/                         # Phases 8-9 signals
│   └── 📁 performance/                    # Phase 11 data
│       ├── 📁 trades/                     # Individual trades
│       ├── 📁 daily/                       # Daily summaries
│       └── 📁 monthly/                     # Monthly summaries
│
├── 📁 logs/                               # Rotating logs
│
├── 📁 PHASE 1 - DATA/
│   ├── data_fetcher.py
│   └── market_regime.py
│
├── 📁 PHASE 2 - TECHNICAL/
│   ├── technical_pipeline.py
│   ├── strategies.py
│   ├── technical_analyzer.py
│   ├── market_structure.py
│   ├── price_location.py
│   ├── price_action.py
│   ├── enhanced_patterns.py
│   └── dynamic_indicators.py
│
├── 📁 PHASE 3 - MTF/
│   ├── mtf_pipeline.py
│   ├── multi_timeframe.py
│   └── high_timeframe_confirmer.py
│
├── 📁 PHASE 4 - SMART MONEY/
│   ├── smart_money_pipeline.py
│   ├── liquidity.py
│   ├── orderflow.py
│   ├── microstructure.py
│   └── market_maker_model.py
│
├── 📁 PHASE 5 - LIGHT CONFIRM/
│   ├── light_confirm_pipeline.py
│   ├── cross_asset_engine.py
│   ├── funding_oi_engine.py
│   ├── sentiment.py
│   ├── correlation_analyzer.py
│   └── volume_analyzer.py
│
├── 📁 PHASE 6 - RISK/
│   ├── risk_pipeline.py
│   ├── risk_manager.py
│   └── enhanced_risk_manager.py
│
├── 📁 PHASE 7 - TIMING/
│   ├── timing_pipeline.py
│   └── entry_timing_predictor.py
│
├── 📁 PHASE 8 - SCORING/
│   └── final_scoring_pipeline.py
│
├── 📁 PHASE 9 - VALIDATION/
│   └── signal_validator.py
│
├── 📁 PHASE 11 - PERFORMANCE/
│   └── performance_tracker.py
│
└── 📁 UTILS/
    ├── import_check.py
    └── backtester.py (optional)
```

---

## HOW IT WORKS

### Signal Flow Example

```
1. DATA FETCHING
   ↓
2. MARKET REGIME DETECTED: "BEAR_TREND"
   ↓
3. TECHNICAL ANALYSIS
   → Strategy: EMA Trend gives SELL signal
   → Score: 0.75 (PASS)
   ↓
4. MTF CONFIRMATION
   → 1h trend: BEAR, 4h trend: BEAR
   → Alignment: ALIGNED_BEARISH
   → Score: 0.88 (PASS)
   ↓
5. SMART MONEY
   → Liquidity sweep detected
   → Order flow shows absorption
   → Score: 0.71 (PASS)
   ↓
6. LIGHT CONFIRMATIONS
   → BTC dominance decreasing (altcoin season)
   → Fear & Greed: 18 (Extreme Fear)
   → Score: 0.76 (PASS)
   ↓
7. RISK MANAGEMENT
   → Stop loss placed below order block
   → Risk/Reward: 1.67
   → Position size: 0.0357 units
   ↓
8. TIMING PREDICTION
   → Entry in ~60 minutes
   → TP in ~55 minutes
   ↓
9. FINAL SCORING
   → Weighted probability: 75.8%
   → Grade: B
   ↓
10. VALIDATION
    → All checks passed
    ↓
11. OUTPUT
    → Displayed in terminal
    → Saved to /signals/final/
    → Recorded in performance tracker
```

---

## OUTPUT EXAMPLES

### Successful Signal Output
```
[FINAL SCORE] ETH/USDT 5m
============================================================
Component Scores:
  Technical:     0.759
  MTF:           0.990
  Smart Money:   0.722
  Light Confirm: 0.600
  Risk:          1.000
  Timing:        0.500
------------------------------------------------------------
Final Probability: 75.8%
Grade: B
Confidence: 89.5%
Edge Persistence: 50.0%
============================================================

[VALIDATION PASSED] ETH/USDT 5m
  Grade: B | Prob: 75.8% | RR: 3.44
  Suggestion: Consider MARKET entry at current price 2028.9816
```

### Summary Output
```
[SIGNALS] Generated: 5
  * BTC/USDT - SELL [B-] (Tech: 0.71, MTF: 0.99, Smart: 0.72, Final: 70.5%) - Regime: SIDEWAYS - RR: 1.67 - Size: 0.0361 units - Entry: ~60 min
     ⚠️ Warnings: Kelly suggests smaller size, RR below optimal: 1.67 (target > 1.80)
  
  * ETH/USDT - SELL [B] (Tech: 0.76, MTF: 0.99, Smart: 0.72, Final: 75.8%) - Regime: BEAR_TREND - RR: 3.44 - Size: 1.2347 units - Entry: ~60 min
     ⚠️ Warnings: Adverse regime: BEAR_TREND, Kelly suggests smaller size
```

### Performance Report (Shutdown)
```
📊 PERFORMANCE REPORT (Last 30 days):
  Win Rate: 55.0%
  Total PnL: $1250.50
  Avg R: 1.23
  Profit Factor: 2.10
  Best Strategies:
    • ema_trend: 67.0%
    • rsi_momentum: 60.0%
```

---

## PERFORMANCE TRACKING

### Files Generated Daily
```
/signals/performance/trades/2026-03-06.json
/signals/performance/daily/2026-03-06.json
/signals/performance/monthly/2026-03.json
```

### Trade Record Example
```json
{
  "signal_id": "ETH/USDT_20260306_185819",
  "symbol": "ETH/USDT",
  "direction": "SELL",
  "entry_price": 2028.98,
  "exit_price": 1950.50,
  "pnl": 78.48,
  "r_multiple": 3.44,
  "outcome": "WIN",
  "strategy_confirmed": "ema_trend, rsi_momentum",
  "market_regime": "BEAR_TREND"
}
```

### Performance Metrics Calculated
- Win Rate
- Profit Factor
- Sharpe Ratio
- Sortino Ratio
- Calmar Ratio
- Maximum Drawdown
- Kelly Fraction
- Risk of Ruin
- Edge Decay Rate

---

## TROUBLESHOOTING

### Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| `No module named 'ccxt'` | Run `pip install -r requirements_ml.txt` |
| `Failed to fetch open interest` | Normal for spot pairs - uses fallback |
| No signals generated | Lower thresholds temporarily: `TECHNICAL_MIN_SCORE=0.50` |
| System crashes on startup | Check `.env` file exists and has correct format |
| Signals stuck at Phase 7 | Add `signal.status = SignalStatus.TIMING_PASSED` in timing_pipeline.py |

### Debug Mode
Set `DEBUG=true` in `.env` to see detailed phase-by-phase output.

---

## AUDIT CHECKLIST

For your friend to audit the system:

### ✅ PHASE 0 - INITIALIZATION
- [ ] All directories created (`/signals/raw`, `/confirmed`, `/final`, `/performance`)
- [ ] Logging works (check `/logs/`)
- [ ] `Signal` object contains all 30+ fields

### ✅ PHASE 1 - DATA
- [ ] Fetches OHLCV for all symbols
- [ ] Market regime detected correctly
- [ ] Error handling for failed fetches

### ✅ PHASE 2 - TECHNICAL
- [ ] All 8 strategies run without errors
- [ ] Technical score calculated
- [ ] Raw signals saved to `/signals/raw/`

### ✅ PHASE 3 - MTF
- [ ] Higher timeframe data fetched
- [ ] Stacking/hierarchy scores calculated
- [ ] Signals filtered below threshold

### ✅ PHASE 4 - SMART MONEY
- [ ] Liquidity analysis runs
- [ ] Order flow analysis runs
- [ ] Microstructure analysis runs
- [ ] Market maker analysis with fallback

### ✅ PHASE 5 - LIGHT CONFIRM
- [ ] Cross-asset correlation calculated
- [ ] Funding/OI data (with fallback)
- [ ] Fear & Greed fetched
- [ ] BTC dominance analyzed

### ✅ PHASE 6 - RISK
- [ ] Stop loss calculated correctly
- [ ] Take profit calculated correctly
- [ ] Position sizing works
- [ ] Kelly criterion applied

### ✅ PHASE 7 - TIMING
- [ ] Entry timing predicted
- [ ] TP timing predicted
- [ ] Confidence levels assigned

### ✅ PHASE 8 - SCORING
- [ ] Weights sum to 1.0
- [ ] Bayesian adjustment works
- [ ] Grades assigned correctly

### ✅ PHASE 9 - VALIDATION
- [ ] All 12 checks performed
- [ ] Warnings and suggestions generated
- [ ] Duplicate signals prevented

### ✅ PHASE 10 - OUTPUT
- [ ] Final signals displayed with grade
- [ ] Warnings shown
- [ ] Suggestions shown

### ✅ PHASE 11 - PERFORMANCE
- [ ] Trades recorded
- [ ] Daily summaries generated
- [ ] Monthly summaries generated
- [ ] Win rates per strategy calculated

### ✅ OVERALL
- [ ] System runs 24/7 without crashing
- [ ] All modules have try/except blocks
- [ ] No API keys required for basic operation
- [ ] Signals flow through all phases

---

## ⚠️ DISCLAIMER

**This is a professional trading tool for educational and research purposes only.**

- Not financial advice
- Past performance does not guarantee future results
- Always test with small amounts first
- You are responsible for your own trading decisions
- The authors take no responsibility for financial losses

---

## 📞 SUPPORT

For issues or questions:
1. Check the logs in `/logs/`
2. Run `import_check.py` to verify dependencies
3. Review the phase output to see where signals fail

---

**Version:** 1.0.0  
**Last Updated:** March 2026  
**Author:** Shehzad
