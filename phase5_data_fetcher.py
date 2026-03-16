# phase5_data_fetcher.py
import ccxt
import pandas as pd
import time
import requests
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
from config import Config
from threading import Lock

import logging
logging.getLogger('ccxt').setLevel(logging.ERROR)

class Phase5DataFetcher:
    """
    Dedicated data fetcher for Phase 5 (Light Confirmations)
    Uses separate API keys to not affect main system
    """
    
    _instance = None
    _lock = Lock()
    
    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cls._instance
    
    def __init__(self):
        if hasattr(self, 'initialized'):
            return
        
        # Use Phase 5 specific API keys from config
        self.binance_api_key = Config.PHASE5_BINANCE_API_KEY
        self.binance_api_secret = Config.PHASE5_BINANCE_API_SECRET
        self.use_futures = Config.PHASE5_USE_FUTURES
        
        self.cache = {}
        self.cache_timestamps = {}
        self.retry_count = 3
        self.retry_delay = 1
        
        # Initialize spot connection
        self.spot_exchange = self._init_exchange('spot')
        
        # Initialize futures connection if enabled
        self.futures_exchange = None
        if self.use_futures:
            self.futures_exchange = self._init_exchange('future')
        
        self.initialized = True
        logging.info("Phase5DataFetcher initialized")
        logging.info(f"  Futures enabled: {self.use_futures}")
    
    def _init_exchange(self, market_type: str) -> ccxt.Exchange:
        """Initialize exchange with specific market type"""
        options = {
            'enableRateLimit': True,
            'timeout': 30000,
            'options': {
                'defaultType': market_type
            }
        }
        
        # Add API credentials if available
        if self.binance_api_key and self.binance_api_secret:
            options['apiKey'] = self.binance_api_key
            options['secret'] = self.binance_api_secret
        
        for attempt in range(self.retry_count):
            try:
                exchange = ccxt.binance(options)
                exchange.load_markets()
                logging.info(f"Connected to Binance {market_type}")
                return exchange
            except Exception as e:
                logging.warning(f"Exchange init attempt {attempt + 1} failed: {e}")
                if attempt < self.retry_count - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    logging.error(f"Failed to initialize Binance {market_type}")
                    return None
    
    # ==================== SPOT MARKET METHODS ====================
    
    def fetch_ohlcv(self, symbol: str, timeframe: str = '1h', limit: int = 200) -> pd.DataFrame:
        """Fetch OHLCV data for cross-asset correlation"""
        cache_key = f"ohlcv:{symbol}:{timeframe}:{limit}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key].copy()
        
        if not self.spot_exchange:
            return pd.DataFrame()
        
        for attempt in range(self.retry_count):
            try:
                ohlcv = self.spot_exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
                
                if not ohlcv:
                    return pd.DataFrame()
                
                df = pd.DataFrame(
                    ohlcv, 
                    columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
                )
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                
                df = df.dropna()
                
                self.cache[cache_key] = df.copy()
                self.cache_timestamps[cache_key] = datetime.now()
                
                return df
                
            except Exception as e:
                logging.warning(f"OHLCV fetch attempt {attempt + 1} failed: {e}")
                if attempt < self.retry_count - 1:
                    time.sleep(self.retry_delay)
        
        return pd.DataFrame()
    
    def fetch_multiple_ohlcv(self, symbols: List[str], timeframe: str = '1h', limit: int = 200) -> Dict[str, pd.DataFrame]:
        """Fetch OHLCV for multiple symbols (for correlation)"""
        results = {}
        for symbol in symbols:
            df = self.fetch_ohlcv(symbol, timeframe, limit)
            if not df.empty:
                results[symbol] = df
        return results
    
    # ==================== FUTURES MARKET METHODS ====================
    
    def fetch_funding_rate(self, symbol: str) -> Dict[str, Any]:
        """
        Fetch current funding rate from Binance Futures
        Returns dict with funding rate and next funding time
        """
        if not self.futures_exchange:
            return {'current_rate': 0.0, 'next_funding_time': None}
        
        cache_key = f"funding:{symbol}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key].copy()
        
        try:
            # Convert symbol from BTC/USDT to BTCUSDT
            futures_symbol = symbol.replace('/', '')
            
            funding = self.futures_exchange.fetch_funding_rate(futures_symbol)
            
            result = {
                'current_rate': float(funding['fundingRate']),
                'next_funding_time': funding.get('nextFundingTime'),
                'timestamp': datetime.now().isoformat()
            }
            
            self.cache[cache_key] = result
            self.cache_timestamps[cache_key] = datetime.now()
            
            return result
            
        except Exception as e:
            logging.warning(f"Failed to fetch funding rate for {symbol}: {e}")
            return {'current_rate': 0.0, 'next_funding_time': None}
    
    def fetch_open_interest(self, symbol: str) -> Dict[str, Any]:
        """
        Fetch open interest from Binance Futures
        """
        if not self.futures_exchange:
            return {'open_interest': 0.0, 'value': 0.0}
        
        cache_key = f"oi:{symbol}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key].copy()
        
        try:
            futures_symbol = symbol.replace('/', '')
            
            oi = self.futures_exchange.fetch_open_interest(futures_symbol)
            
            result = {
                'open_interest': float(oi['openInterestAmount']),
                'value': float(oi['openInterestValue']),
                'timestamp': datetime.now().isoformat()
            }
            
            self.cache[cache_key] = result
            self.cache_timestamps[cache_key] = datetime.now()
            
            return result
            
        except Exception as e:
            logging.warning(f"Failed to fetch open interest for {symbol}: {e}")
            return {'open_interest': 0.0, 'value': 0.0}
    
    def fetch_funding_rate_history(self, symbol: str, limit: int = 8) -> List[float]:
        """
        Fetch recent funding rate history (last 8 hours = 1 day for 8h funding)
        """
        if not self.futures_exchange:
            return []
        
        cache_key = f"funding_history:{symbol}:{limit}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key].copy()
        
        try:
            futures_symbol = symbol.replace('/', '')
            
            # Some exchanges have this method
            if hasattr(self.futures_exchange, 'fetch_funding_rate_history'):
                history = self.futures_exchange.fetch_funding_rate_history(
                    futures_symbol, limit=limit
                )
                rates = [float(h['fundingRate']) for h in history]
                
                self.cache[cache_key] = rates
                self.cache_timestamps[cache_key] = datetime.now()
                
                return rates
            
            return []
            
        except Exception as e:
            logging.warning(f"Failed to fetch funding history for {symbol}: {e}")
            return []
    
    def fetch_long_short_ratio(self, symbol: str) -> Dict[str, float]:
        """
        Fetch long/short ratio (if available)
        """
        if not self.futures_exchange:
            return {'ratio': 1.0, 'long_account': 0.5, 'short_account': 0.5}
        
        cache_key = f"lsratio:{symbol}"
        
        if self._is_cache_valid(cache_key):
            return self.cache[cache_key].copy()
        
        try:
            futures_symbol = symbol.replace('/', '')
            
            # This is exchange-specific, may not be available in all ccxt
            if hasattr(self.futures_exchange, 'fetch_long_short_ratio'):
                ratio_data = self.futures_exchange.fetch_long_short_ratio(futures_symbol)
                
                result = {
                    'ratio': float(ratio_data.get('longShortRatio', 1.0)),
                    'long_account': float(ratio_data.get('longAccount', 0.5)),
                    'short_account': float(ratio_data.get('shortAccount', 0.5)),
                    'timestamp': datetime.now().isoformat()
                }
                
                self.cache[cache_key] = result
                self.cache_timestamps[cache_key] = datetime.now()
                
                return result
            
        except Exception as e:
            logging.warning(f"Failed to fetch long/short ratio for {symbol}: {e}")
        
        return {'ratio': 1.0, 'long_account': 0.5, 'short_account': 0.5}
    
    # ==================== GENERAL METHODS ====================
    
    def _get_cache_key(self, symbol: str, timeframe: str, limit: int) -> str:
        return f"{symbol}:{timeframe}:{limit}"
    
    def _is_cache_valid(self, key: str) -> bool:
        if not Config.ENABLE_CACHING:
            return False
        if key not in self.cache_timestamps:
            return False
        age = (datetime.now() - self.cache_timestamps[key]).total_seconds()
        return age < Config.PHASE5_CACHE_TTL
    
    def clear_cache(self):
        self.cache.clear()
        self.cache_timestamps.clear()
        logging.info("Phase5DataFetcher cache cleared")