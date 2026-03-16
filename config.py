# config.py - MASTER CONFIGURATION FOR COMPLETE TRADING SYSTEM
"""
Complete configuration for all 11 phases of the trading system.
All settings can be overridden via environment variables (.env file).
"""
import os
from typing import List, Dict, Any


def _bool_env(name: str, default: str = 'false') -> bool:
    """Convert environment variable to boolean."""
    return os.getenv(name, default).strip().lower() in {'1', 'true', 'yes', 'on'}


def _float_env(name: str, default: float) -> float:
    """Convert environment variable to float."""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _int_env(name: str, default: int) -> int:
    """Convert environment variable to integer."""
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _str_env(name: str, default: str) -> str:
    """Get string environment variable."""
    return os.getenv(name, default)


def _list_env(name: str, default: str, separator: str = ',') -> List[str]:
    """Convert environment variable to list."""
    return [item.strip() for item in os.getenv(name, default).split(separator) if item.strip()]


class Config:
    """Master configuration class for trading system."""
    
    # =========================================================================
    # SYSTEM DEBUGGING & MODE
    # =========================================================================
    DEBUG: bool = _bool_env('DEBUG', 'true')
    VECTORIZED: bool = _bool_env('VECTORIZED', 'true')
    VERBOSE: bool = _bool_env('VERBOSE', 'true')
    TRADING_MODE: str = "manual"  # "manual" only (auto not implemented)

    # =========================================================================
    # EXCHANGE CONFIGURATION
    # =========================================================================
    EXCHANGE: str = _str_env('EXCHANGE', 'binance')
    ENABLE_RATE_LIMIT: bool = True
    BINANCE_API_KEY: str = _str_env('BINANCE_API_KEY', '')
    BINANCE_API_SECRET: str = _str_env('BINANCE_API_SECRET', '')
    BINANCE_API_TYPE: str = _str_env('BINANCE_API_TYPE', 'spot')
    BINANCE_USE_TESTNET: bool = _bool_env('BINANCE_USE_TESTNET', 'false')

    # =========================================================================
    # TIMEFRAMES
    # =========================================================================
    PRIMARY_TIMEFRAME: str = _str_env('PRIMARY_TIMEFRAME', '5m')
    SCALPING_TIMEFRAMES: List[str] = _list_env('SCALPING_TIMEFRAMES', '5m,15m,30m')
    HIGHER_TIMEFRAMES: List[str] = _list_env('HIGHER_TIMEFRAMES', '15m,1h,4h')

    # =========================================================================
    # DATA & INDICATORS
    # =========================================================================
    LOOKBACK_PERIOD: int = _int_env('LOOKBACK_PERIOD', 500)
    MIN_CANDLES_REQUIRED: int = _int_env('MIN_CANDLES_REQUIRED', 100)
    ATR_WINDOW: int = _int_env('ATR_WINDOW', 14)
    
    # Cache settings
    ENABLE_CACHING: bool = _bool_env('ENABLE_CACHING', 'true')
    CACHE_TTL_SECONDS: int = _int_env('CACHE_TTL_SECONDS', 60)

    # =========================================================================
    # PHASE 1 - MARKET REGIME DETECTION
    # =========================================================================
    TREND_REGIME_ADX_THRESHOLD: float = _float_env('TREND_REGIME_ADX_THRESHOLD', 25.0)
    RANGE_REGIME_ADX_THRESHOLD: float = _float_env('RANGE_REGIME_ADX_THRESHOLD', 20.0)

    # =========================================================================
    # PHASE 2 - TECHNICAL ANALYSIS
    # =========================================================================
    TECHNICAL_MIN_SCORE: float = _float_env('TECHNICAL_MIN_SCORE', 0.72)
    
    # Indicator settings
    EMA_FAST: int = _int_env('EMA_FAST', 8)
    EMA_MEDIUM: int = _int_env('EMA_MEDIUM', 21)
    EMA_SLOW: int = _int_env('EMA_SLOW', 50)
    RSI_OVERSOLD: int = _int_env('RSI_OVERSOLD', 30)
    RSI_OVERBOUGHT: int = _int_env('RSI_OVERBOUGHT', 70)
    
    # Volume & volatility gates
    MIN_VOLUME_RATIO: float = _float_env('MIN_VOLUME_RATIO', 0.8)
    MIN_VOLATILITY_ATR_PCT: float = _float_env('MIN_VOLATILITY_ATR_PCT', 0.002)
    MAX_VOLATILITY_ATR_PCT: float = _float_env('MAX_VOLATILITY_ATR_PCT', 0.08)
    
    # Legacy microstructure settings
    MICROSTRUCTURE_ENABLED: bool = _bool_env('MICROSTRUCTURE_ENABLED', 'true')
    FVG_THRESHOLD: float = _float_env('FVG_THRESHOLD', 0.002)
    LIQUIDITY_MERGE_THRESHOLD: float = _float_env('LIQUIDITY_MERGE_THRESHOLD', 0.0015)

    # =========================================================================
    # PHASE 2 - STRATEGY CONFIGURATION
    # =========================================================================
    STRATEGIES: Dict[str, bool] = {
        # Core strategies
        'EMA Trend': _bool_env('STRATEGY_EMA_TREND', 'true'),
        'MACD Crossover': _bool_env('STRATEGY_MACD_CROSSOVER', 'true'),
        'RSI Momentum': _bool_env('STRATEGY_RSI_MOMENTUM', 'true'),
        'Bollinger Bands': _bool_env('STRATEGY_BOLLINGER_BANDS', 'true'),
        'Volume Spike': _bool_env('STRATEGY_VOLUME_SPIKE', 'true'),
        'Support Resistance': _bool_env('STRATEGY_SR', 'true'),
        'Smart Money': _bool_env('STRATEGY_SMART_MONEY', 'true'),
        'Pattern Recognition': _bool_env('STRATEGY_PATTERN', 'true'),
        
        # Advanced strategies
        'Trend Momentum': _bool_env('STRATEGY_TREND_MOMENTUM', 'true'),
        'Volatility Breakout': _bool_env('STRATEGY_VOLATILITY_BREAKOUT', 'true'),
        'Liquidity Sweep': _bool_env('STRATEGY_LIQUIDITY_SWEEP', 'true'),
        'Order Block': _bool_env('STRATEGY_ORDER_BLOCK', 'true'),
        'Market Maker': _bool_env('STRATEGY_MARKET_MAKER', 'true'),
        'AI Probability': _bool_env('STRATEGY_AI_PROBABILITY', 'true'),
        'Whale Liquidation': _bool_env('STRATEGY_WHALE_LIQUIDATION', 'true'),
        'Smart Money Flow': _bool_env('STRATEGY_SMART_MONEY_FLOW', 'true'),
        'MTF Fusion': _bool_env('STRATEGY_MTF_FUSION', 'true'),
        'VSA Smart Zone': _bool_env('STRATEGY_VSA_SMART_ZONE', 'true'),
        'VWAP Reversion': _bool_env('STRATEGY_VWAP', 'true'),
    }
    
    STRATEGY_WEIGHTS: Dict[str, float] = {
        # Core strategies
        'EMA Trend': _float_env('WEIGHT_EMA_TREND', 1.0),
        'MACD Crossover': _float_env('WEIGHT_MACD_CROSSOVER', 1.0),
        'RSI Momentum': _float_env('WEIGHT_RSI_MOMENTUM', 1.0),
        'Bollinger Bands': _float_env('WEIGHT_BOLLINGER_BANDS', 1.0),
        'Volume Spike': _float_env('WEIGHT_VOLUME_SPIKE', 1.0),
        'Support Resistance': _float_env('WEIGHT_SR', 1.0),
        'Smart Money': _float_env('WEIGHT_SMART_MONEY', 1.2),
        'Pattern Recognition': _float_env('WEIGHT_PATTERN', 1.1),
        
        # Advanced strategies
        'Trend Momentum': _float_env('WEIGHT_TREND_MOMENTUM', 1.2),
        'Volatility Breakout': _float_env('WEIGHT_VOLATILITY_BREAKOUT', 1.2),
        'Liquidity Sweep': _float_env('WEIGHT_LIQUIDITY_SWEEP', 1.3),
        'Order Block': _float_env('WEIGHT_ORDER_BLOCK', 1.3),
        'Market Maker': _float_env('WEIGHT_MARKET_MAKER', 1.3),
        'AI Probability': _float_env('WEIGHT_AI_PROBABILITY', 1.4),
        'Whale Liquidation': _float_env('WEIGHT_WHALE_LIQUIDATION', 1.2),
        'Smart Money Flow': _float_env('WEIGHT_SMART_MONEY_FLOW', 1.3),
        'MTF Fusion': _float_env('WEIGHT_MTF_FUSION', 1.3),
        'VSA Smart Zone': _float_env('WEIGHT_VSA_SMART_ZONE', 1.3),
        'VWAP Reversion': _float_env('WEIGHT_VWAP', 1.0),
    }

    # =========================================================================
    # PHASE 3 - MTF CONFIRMATION
    # =========================================================================
    MTF_MIN_SCORE: float = _float_env('MTF_MIN_SCORE', 0.70)
    MTF_MIN_CONFIRM: int = _int_env('MTF_MIN_CONFIRM', 2)

    # =========================================================================
    # PHASE 4 - SMART MONEY
    # =========================================================================
    SMART_MONEY_MIN_SCORE: float = _float_env('SMART_MONEY_MIN_SCORE', 0.65)
    
    # Smart Money module toggles
    ENABLE_LIQUIDITY_ANALYSIS: bool = _bool_env('ENABLE_LIQUIDITY_ANALYSIS', 'true')
    ENABLE_ORDERFLOW_ANALYSIS: bool = _bool_env('ENABLE_ORDERFLOW_ANALYSIS', 'true')
    ENABLE_MICROSTRUCTURE_ANALYSIS: bool = _bool_env('ENABLE_MICROSTRUCTURE_ANALYSIS', 'true')
    ENABLE_MARKET_MAKER_ANALYSIS: bool = _bool_env('ENABLE_MARKET_MAKER_ANALYSIS', 'true')
    
    # Order flow settings
    LARGE_ORDER_USDT: float = _float_env('LARGE_ORDER_USDT', 50000)
    SPREAD_THRESHOLD: float = _float_env('SPREAD_THRESHOLD', 0.005)
    
    # Smart Money weights (must sum to 1.0)
    SMART_MONEY_WEIGHTS: Dict[str, float] = {
        'liquidity': _float_env('SM_WEIGHT_LIQUIDITY', 0.25),
        'orderflow': _float_env('SM_WEIGHT_ORDERFLOW', 0.25),
        'microstructure': _float_env('SM_WEIGHT_MICROSTRUCTURE', 0.25),
        'market_maker': _float_env('SM_WEIGHT_MARKET_MAKER', 0.25)
    }

    # =========================================================================
    # PHASE 5 - LIGHT CONFIRMATIONS
    # =========================================================================
    # Separate API keys for Phase 5
    PHASE5_BINANCE_API_KEY: str = _str_env('PHASE5_BINANCE_API_KEY', '')
    PHASE5_BINANCE_API_SECRET: str = _str_env('PHASE5_BINANCE_API_SECRET', '')
    PHASE5_USE_FUTURES: bool = _bool_env('PHASE5_USE_FUTURES', 'true')
    
    # Light confirm module toggles
    ENABLE_CROSS_ASSET: bool = _bool_env('ENABLE_CROSS_ASSET', 'true')
    ENABLE_FUNDING_OI: bool = _bool_env('ENABLE_FUNDING_OI', 'true')
    ENABLE_SENTIMENT: bool = _bool_env('ENABLE_SENTIMENT', 'true')
    ENABLE_CORRELATION: bool = _bool_env('ENABLE_CORRELATION', 'true')
    ENABLE_VOLUME_ANALYSIS: bool = _bool_env('ENABLE_VOLUME_ANALYSIS', 'true')
    
    # Light confirm filter (low threshold)
    LIGHT_CONFIRM_MIN_SCORE: float = _float_env('LIGHT_CONFIRM_MIN_SCORE', 0.40)
    
    # Phase 5 cache settings
    PHASE5_CACHE_TTL: int = _int_env('PHASE5_CACHE_TTL', 300)  # 5 minutes
    
    # Light confirm weights (sum to 0.65 as per plan)
    LIGHT_CONFIRM_WEIGHTS: Dict[str, float] = {
        'cross_asset': _float_env('WEIGHT_CROSS_ASSET', 0.15),
        'funding_oi': _float_env('WEIGHT_FUNDING_OI', 0.15),
        'sentiment': _float_env('WEIGHT_SENTIMENT', 0.15),
        'correlation': _float_env('WEIGHT_CORRELATION', 0.10),
        'volume': _float_env('WEIGHT_VOLUME', 0.10)
    }

    # =========================================================================
    # PHASE 6 - RISK MANAGEMENT
    # =========================================================================
    # Portfolio settings
    PORTFOLIO_VALUE: float = _float_env('PORTFOLIO_VALUE', 1000.0)
    MAX_RISK_PER_TRADE: float = _float_env('MAX_RISK_PER_TRADE', 0.02)
    MAX_POSITION_CONCENTRATION: float = _float_env('MAX_POSITION_CONCENTRATION', 0.25)
    MIN_RISK_REWARD: float = _float_env('MIN_RISK_REWARD', 1.4)
    
    # Kelly settings
    ENABLE_KELLY: bool = _bool_env('ENABLE_KELLY', 'true')
    KELLY_FRACTION: float = _float_env('KELLY_FRACTION', 0.25)
    
    # ATR-based stops (fallback)
    ATR_STOP_MULTIPLIER: float = _float_env('ATR_STOP_MULTIPLIER', 1.5)
    ATR_TP_MULTIPLIER: float = _float_env('ATR_TP_MULTIPLIER', 3.0)

    # =========================================================================
    # PHASE 7 - TIMING PREDICTOR
    # =========================================================================
    TIMING_MIN_CONFIDENCE: float = _float_env('TIMING_MIN_CONFIDENCE', 0.3)
    TIMING_ENABLE_ENSEMBLE: bool = _bool_env('TIMING_ENABLE_ENSEMBLE', 'true')
    TIMING_ATR_LOOKBACK: int = _int_env('TIMING_ATR_LOOKBACK', 20)
    TIMING_VELOCITY_LOOKBACK: int = _int_env('TIMING_VELOCITY_LOOKBACK', 10)

    # =========================================================================
    # PHASE 8 - FINAL SCORING
    # =========================================================================
    # Weights (must sum to 1.0)
    FINAL_WEIGHT_TECHNICAL: float = _float_env('FINAL_WEIGHT_TECHNICAL', 0.25)
    FINAL_WEIGHT_MTF: float = _float_env('FINAL_WEIGHT_MTF', 0.20)
    FINAL_WEIGHT_SMART_MONEY: float = _float_env('FINAL_WEIGHT_SMART_MONEY', 0.20)
    FINAL_WEIGHT_LIGHT_CONFIRM: float = _float_env('FINAL_WEIGHT_LIGHT_CONFIRM', 0.15)
    FINAL_WEIGHT_RISK: float = _float_env('FINAL_WEIGHT_RISK', 0.10)
    FINAL_WEIGHT_TIMING: float = _float_env('FINAL_WEIGHT_TIMING', 0.10)
    
    # Grade thresholds
    FINAL_GRADE_A: float = _float_env('FINAL_GRADE_A', 0.80)
    FINAL_GRADE_B: float = _float_env('FINAL_GRADE_B', 0.70)
    FINAL_GRADE_C: float = _float_env('FINAL_GRADE_C', 0.60)
    FINAL_GRADE_D: float = _float_env('FINAL_GRADE_D', 0.50)

    # =========================================================================
    # PHASE 9 - FINAL VALIDATION
    # =========================================================================
    FINAL_MIN_PROBABILITY: float = _float_env('FINAL_MIN_PROBABILITY', 0.65)
    MAX_SIGNAL_AGE_MINUTES: int = _int_env('MAX_SIGNAL_AGE_MINUTES', 120)
    TIME_FILTER_ENABLED: bool = _bool_env('TIME_FILTER_ENABLED', 'true')

    # =========================================================================
    # PHASE 10 - COOLDOWN
    # =========================================================================
    SYMBOL_COOLDOWN_MINUTES: int = _int_env('SYMBOL_COOLDOWN_MINUTES', 60)

    # =========================================================================
    # PHASE 11 - PERFORMANCE TRACKING
    # =========================================================================
    ENABLE_PERFORMANCE_TRACKING: bool = _bool_env('ENABLE_PERFORMANCE_TRACKING', 'true')
    PERFORMANCE_CLEANUP_DAYS: int = _int_env('PERFORMANCE_CLEANUP_DAYS', 90)
    ADAPTIVE_WEIGHTS: bool = _bool_env('ADAPTIVE_WEIGHTS', 'false')
    MIN_TRADES_FOR_ADAPTIVE: int = _int_env('MIN_TRADES_FOR_ADAPTIVE', 20)

    # =========================================================================
    # TARGET SYMBOLS
    # =========================================================================
    TARGET_COINS: List[str] = _list_env('TARGET_COINS', 
        'BTC/USDT,ETH/USDT,BNB/USDT,SOL/USDT,ADA/USDT,XRP/USDT,DOT/USDT,DOGE/USDT,SHIB/USDT,AVAX/USDT,LINK/USDT,TRX/USDT,MATIC/USDT,UNI/USDT,ATOM/USDT,ETC/USDT,XLM/USDT,BCH/USDT,ALGO/USDT,VET/USDT,FIL/USDT,ICP/USDT,THETA/USDT,FTM/USDT,EOS/USDT,AAVE/USDT,NEAR/USDT,FLOW/USDT,EGLD/USDT,AXS/USDT,XTZ/USDT,SAND/USDT,MANA/USDT,CAKE/USDT,CHZ/USDT,GALA/USDT,ENJ/USDT,IOTA/USDT,ZEC/USDT,DASH/USDT,COMP/USDT,YFI/USDT,SNX/USDT,BATUSDT,ZIL/USDT,QTUM/USDT,ICX/USDT,OMG/USDT,WAVES/USDT,ONT/USDT')


# Create a singleton instance
config = Config()