# # entry_timing_predictor.py - ENHANCED VERSION
# """
# Advanced Entry Timing Prediction Engine v2.0
# - Multi-model ensemble prediction
# - Market regime-based adjustments
# - Historical pattern matching
# - Volatility-weighted predictions
# - Machine learning inspired features
# """
# import numpy as np
# import pandas as pd
# from typing import Dict, List, Optional, Tuple, Any
# from datetime import datetime, timedelta
# from dataclasses import dataclass
# from enum import Enum
# import logging
# from scipy import stats
# from collections import deque
# import joblib  # For saving/loading trained models

# class TimingConfidence(Enum):
#     VERY_HIGH = "VERY_HIGH"  # >80% confidence
#     HIGH = "HIGH"            # 60-80% confidence
#     MODERATE = "MODERATE"    # 40-60% confidence
#     LOW = "LOW"              # 20-40% confidence
#     VERY_LOW = "VERY_LOW"    # <20% confidence

# @dataclass
# class TimingPrediction:
#     """Complete timing prediction result"""
#     # Entry timing
#     expected_candles_to_entry: int
#     expected_minutes_to_entry: int
#     entry_confidence: float
#     entry_confidence_level: TimingConfidence
#     entry_time_range_low: int  # Minimum minutes expected
#     entry_time_range_high: int  # Maximum minutes expected
    
#     # Take profit timing
#     expected_candles_to_tp: int
#     expected_minutes_to_tp: int
#     tp_confidence: float
#     tp_confidence_level: TimingConfidence
#     tp_time_range_low: int
#     tp_time_range_high: int
    
#     # Detailed metrics
#     avg_candle_speed: float  # Average price movement per candle (in ATR %)
#     volatility_regime: str
#     momentum_score: float
#     congestion_level: float  # 0-1, higher means more congested
#     acceleration_factor: float  # How fast price is accelerating
#     volume_profile_score: float  # Volume confirmation
    
#     # Time-based predictions
#     estimated_entry_time: Optional[datetime] = None
#     estimated_tp_time: Optional[datetime] = None
    
#     # New: Range predictions
#     entry_window_start: Optional[datetime] = None
#     entry_window_end: Optional[datetime] = None
#     tp_window_start: Optional[datetime] = None
#     tp_window_end: Optional[datetime] = None
    
#     # Reasons for prediction
#     reasons: List[str] = None
    
#     # Raw data for debugging
#     raw_metrics: Dict[str, Any] = None

# class EntryTimingPredictor:
#     """
#     Advanced timing predictor using multiple models and techniques
#     """
    
#     def __init__(self):
#         self.prediction_history = deque(maxlen=1000)
#         self.candle_patterns = {}  # Store historical candle patterns
#         self.trained_models = {}   # Store trained ML models
        
#         # Advanced parameters
#         self.atr_lookback = 20      # For ATR calculation
#         self.velocity_lookback = 10  # For price velocity
#         self.acceleration_lookback = 5  # For acceleration
#         self.pattern_lookback = 50   # For pattern recognition
#         self.volume_lookback = 20    # For volume analysis
        
#         # Load historical patterns if available
#         self._load_historical_patterns()
        
#         logging.info("Advanced EntryTimingPredictor v2.0 initialized")
    
#     def _load_historical_patterns(self):
#         """Load previously saved patterns for matching"""
#         try:
#             import joblib
#             self.pattern_library = joblib.load('data/pattern_library.pkl')
#         except:
#             self.pattern_library = []
    
#     def predict_entry_timing(self, df: pd.DataFrame, signal: Dict) -> TimingPrediction:
#         """
#         Predict time until entry and take profit using multiple models
        
#         Args:
#             df: OHLCV DataFrame
#             signal: Signal dictionary with direction, entry_zone, etc.
        
#         Returns:
#             Complete timing prediction with ranges
#         """
#         try:
#             current_price = float(df['close'].iloc[-1])
#             direction = signal.get('direction', 'BUY')
#             entry_zone_low = signal.get('entry_zone_low', current_price * 0.99)
#             entry_zone_high = signal.get('entry_zone_high', current_price * 1.01)
#             take_profit = signal.get('take_profit')
            
#             # ===== 1. CALCULATE CORE METRICS =====
#             atr = self._calculate_current_atr(df)
#             atr_pct = atr / current_price
            
#             # Multiple timeframe velocity
#             velocity_5 = self._calculate_price_velocity(df, window=5)
#             velocity_10 = self._calculate_price_velocity(df, window=10)
#             velocity_20 = self._calculate_price_velocity(df, window=20)
            
#             # Acceleration and momentum
#             acceleration = self._calculate_price_acceleration(df)
#             momentum = self._calculate_momentum_score(df)
            
#             # Volatility regime with multiple metrics
#             vol_regime = self._detect_volatility_regime(df)
#             vol_percentile = self._calculate_volatility_percentile(df)
            
#             # Market microstructure
#             congestion = self._calculate_congestion(df)
#             volume_profile = self._analyze_volume_profile(df)
#             bid_ask_imbalance = self._estimate_bid_ask_imbalance(df)
            
#             # ===== 2. DISTANCE CALCULATIONS =====
#             entry_distance = self._calculate_distance_to_zone(
#                 current_price, direction, entry_zone_low, entry_zone_high
#             )
            
#             # ===== 3. MULTIPLE PREDICTION MODELS =====
            
#             # Model 1: ATR-based (reliable base)
#             entry_candles_model1 = self._atr_based_prediction(entry_distance, atr, df)
            
#             # Model 2: Velocity-based (good for trends)
#             entry_candles_model2 = self._velocity_based_prediction(
#                 entry_distance, velocity_5, velocity_10, velocity_20
#             )
            
#             # Model 3: Pattern-based (learns from history)
#             entry_candles_model3 = self._pattern_based_prediction(
#                 df, direction, entry_distance, atr_pct
#             )
            
#             # Model 4: Regime-based (adjusts for market type)
#             entry_candles_model4 = self._regime_based_prediction(
#                 entry_distance, vol_regime, congestion
#             )
            
#             # Model 5: Volume-weighted (confirmation)
#             entry_candles_model5 = self._volume_weighted_prediction(
#                 entry_distance, volume_profile, bid_ask_imbalance
#             )
            
#             # Model 6: ML-based (if available)
#             entry_candles_model6 = self._ml_based_prediction(df, signal)
            
#             # ===== 4. ENSEMBLE WITH ADAPTIVE WEIGHTS =====
#             weights = self._calculate_adaptive_weights(
#                 vol_regime, momentum, congestion, len(self.prediction_history)
#             )
            
#             models = [
#                 (entry_candles_model1, weights['atr']),
#                 (entry_candles_model2, weights['velocity']),
#                 (entry_candles_model3, weights['pattern']),
#                 (entry_candles_model4, weights['regime']),
#                 (entry_candles_model5, weights['volume']),
#                 (entry_candles_model6, weights['ml']) if entry_candles_model6 != float('inf') else (float('inf'), 0)
#             ]
            
#             entry_candles, confidence_range = self._advanced_ensemble(models)
#             entry_candles = max(1, int(round(entry_candles)))
            
#             # ===== 5. CALCULATE CONFIDENCE RANGES =====
#             entry_minutes = self._candles_to_minutes(entry_candles, df)
#             entry_range_low, entry_range_high = self._calculate_confidence_range(
#                 entry_candles, confidence_range, df
#             )
            
#             # ===== 6. ENTRY CONFIDENCE =====
#             entry_confidence = self._calculate_entry_confidence(
#                 entry_candles, velocity_5, congestion, momentum, vol_regime,
#                 volume_profile, len(self.prediction_history)
#             )
            
#             # ===== 7. TAKE PROFIT PREDICTION (if available) =====
#             tp_candles = 0
#             tp_confidence = 0.5
#             tp_range_low, tp_range_high = 0, 0
            
#             if take_profit:
#                 tp_distance = abs(take_profit - current_price)
                
#                 # Multiple TP models
#                 tp_candles_model1 = self._atr_based_prediction(tp_distance, atr, df)
#                 tp_candles_model2 = self._velocity_based_prediction(
#                     tp_distance, velocity_5, velocity_10, velocity_20
#                 )
#                 tp_candles_model3 = self._momentum_based_prediction(
#                     tp_distance, momentum, atr, vol_regime
#                 )
                
#                 tp_models = [
#                     (tp_candles_model1, 0.4),
#                     (tp_candles_model2, 0.35),
#                     (tp_candles_model3, 0.25)
#                 ]
                
#                 tp_candles, tp_confidence_range = self._advanced_ensemble(tp_models)
#                 tp_candles = max(1, int(round(tp_candles)))
#                 tp_range_low, tp_range_high = self._calculate_confidence_range(
#                     tp_candles, tp_confidence_range, df
#                 )
#                 tp_confidence = entry_confidence * 0.7  # TP harder to predict
            
#             tp_minutes = self._candles_to_minutes(tp_candles, df)
            
#             # ===== 8. TIME ESTIMATES =====
#             now = datetime.now()
#             estimated_entry_time = now + timedelta(minutes=entry_minutes) if entry_minutes > 0 else None
#             estimated_tp_time = now + timedelta(minutes=tp_minutes) if tp_minutes > 0 else None
            
#             entry_window_start = now + timedelta(minutes=entry_range_low)
#             entry_window_end = now + timedelta(minutes=entry_range_high)
#             tp_window_start = now + timedelta(minutes=tp_range_low) if tp_range_low > 0 else None
#             tp_window_end = now + timedelta(minutes=tp_range_high) if tp_range_high > 0 else None
            
#             # ===== 9. COMPILE REASONS =====
#             reasons = self._compile_advanced_reasons(
#                 entry_candles, velocity_5, acceleration, vol_regime,
#                 congestion, momentum, entry_confidence, volume_profile,
#                 entry_range_low, entry_range_high
#             )
            
#             # ===== 10. CREATE PREDICTION =====
#             prediction = TimingPrediction(
#                 expected_candles_to_entry=entry_candles,
#                 expected_minutes_to_entry=entry_minutes,
#                 entry_confidence=round(entry_confidence, 3),
#                 entry_confidence_level=self._get_confidence_level(entry_confidence),
#                 entry_time_range_low=entry_range_low,
#                 entry_time_range_high=entry_range_high,
#                 expected_candles_to_tp=tp_candles,
#                 expected_minutes_to_tp=tp_minutes,
#                 tp_confidence=round(tp_confidence, 3),
#                 tp_confidence_level=self._get_confidence_level(tp_confidence),
#                 tp_time_range_low=tp_range_low,
#                 tp_time_range_high=tp_range_high,
#                 avg_candle_speed=round(atr_pct * 100, 2),
#                 volatility_regime=vol_regime,
#                 momentum_score=round(momentum, 3),
#                 congestion_level=round(congestion, 3),
#                 acceleration_factor=round(acceleration, 4),
#                 volume_profile_score=round(volume_profile, 3),
#                 estimated_entry_time=estimated_entry_time,
#                 estimated_tp_time=estimated_tp_time,
#                 entry_window_start=entry_window_start,
#                 entry_window_end=entry_window_end,
#                 tp_window_start=tp_window_start,
#                 tp_window_end=tp_window_end,
#                 reasons=reasons,
#                 raw_metrics={
#                     'velocity_5': velocity_5,
#                     'velocity_10': velocity_10,
#                     'velocity_20': velocity_20,
#                     'acceleration': acceleration,
#                     'atr_pct': atr_pct,
#                     'entry_distance': entry_distance,
#                     'volume_profile': volume_profile,
#                     'bid_ask_imbalance': bid_ask_imbalance
#                 }
#             )
            
#             # Store for learning
#             self.prediction_history.append({
#                 'timestamp': now,
#                 'prediction': prediction,
#                 'actual': None  # Will be filled by performance tracker
#             })
            
#             return prediction
            
#         except Exception as e:
#             logging.error(f"Error in predict_entry_timing: {e}")
#             return self._default_prediction()
    
#     def _calculate_price_velocity(self, df: pd.DataFrame, window: int = 10) -> float:
#         """
#         Calculate price velocity over specific window
#         Returns average % change per candle
#         """
#         try:
#             if len(df) < window + 1:
#                 return 0.01
            
#             closes = df['close'].values[-window-1:]
#             changes = np.diff(closes) / closes[:-1]
            
#             # Exponential weighting (more recent = higher weight)
#             weights = np.exp(np.linspace(0, 1, len(changes)))
#             weights /= weights.sum()
            
#             velocity = float(np.average(np.abs(changes), weights=weights))
#             return max(0.001, min(0.2, velocity))  # Cap between 0.1% and 20%
            
#         except Exception:
#             return 0.01
    
#     def _calculate_volatility_percentile(self, df: pd.DataFrame) -> float:
#         """Calculate where current volatility ranks historically"""
#         try:
#             if len(df) < 50:
#                 return 0.5
            
#             returns = df['close'].pct_change().dropna()
#             hist_vol = returns.rolling(20).std().dropna()
#             current_vol = hist_vol.iloc[-1]
            
#             percentile = stats.percentileofscore(hist_vol, current_vol) / 100
#             return percentile
            
#         except Exception:
#             return 0.5
    
#     def _analyze_volume_profile(self, df: pd.DataFrame) -> float:
#         """Analyze volume profile for timing confidence"""
#         try:
#             if len(df) < 20:
#                 return 0.5
            
#             recent_volume = df['volume'].iloc[-5:].mean()
#             avg_volume = df['volume'].iloc[-20:].mean()
#             volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1
            
#             # Higher volume = more confident movement
#             return min(1.0, volume_ratio / 2)
            
#         except Exception:
#             return 0.5
    
#     def _estimate_bid_ask_imbalance(self, df: pd.DataFrame) -> float:
#         """Estimate bid-ask imbalance from OHLCV"""
#         try:
#             if len(df) < 10:
#                 return 0
            
#             up_volume = df[df['close'] > df['open']]['volume'].sum()
#             down_volume = df[df['close'] < df['open']]['volume'].sum()
#             total = up_volume + down_volume
            
#             if total > 0:
#                 return (up_volume - down_volume) / total
#             return 0
            
#         except Exception:
#             return 0
    
#     def _velocity_based_prediction(self, distance: float, v5: float, v10: float, v20: float) -> float:
#         """Multi-timespan velocity prediction"""
#         if distance <= 0:
#             return 0
        
#         # Weighted average of different timeframes
#         velocity = v5 * 0.5 + v10 * 0.3 + v20 * 0.2
        
#         if velocity <= 0:
#             return float('inf')
        
#         distance_pct = distance / 100
#         candles = distance_pct / velocity
        
#         return max(1, candles)
    
#     def _calculate_adaptive_weights(self, vol_regime: str, momentum: float,
#                                    congestion: float, history_size: int) -> Dict[str, float]:
#         """Dynamically adjust model weights based on conditions"""
#         weights = {
#             'atr': 0.25,
#             'velocity': 0.25,
#             'pattern': 0.15,
#             'regime': 0.15,
#             'volume': 0.10,
#             'ml': 0.10
#         }
        
#         # Adjust for volatility
#         if vol_regime in ['HIGH', 'VERY_HIGH']:
#             weights['velocity'] += 0.1
#             weights['atr'] -= 0.05
#         elif vol_regime in ['LOW', 'VERY_LOW']:
#             weights['pattern'] += 0.1
#             weights['velocity'] -= 0.05
        
#         # Adjust for momentum
#         if abs(momentum) > 0.5:
#             weights['velocity'] += 0.1
#             weights['regime'] -= 0.05
        
#         # Adjust for congestion
#         if congestion > 0.7:
#             weights['pattern'] += 0.1
#             weights['velocity'] -= 0.1
        
#         # Adjust for historical data
#         if history_size < 50:
#             weights['ml'] = 0  # Not enough data for ML
        
#         # Normalize
#         total = sum(weights.values())
#         for key in weights:
#             weights[key] /= total
        
#         return weights
    
#     def _advanced_ensemble(self, models: List[Tuple[float, float]]) -> Tuple[float, float]:
#         """
#         Advanced ensemble with confidence range
#         Returns: (prediction, confidence_range)
#         """
#         valid_predictions = []
#         valid_weights = []
        
#         for pred, weight in models:
#             if pred != float('inf') and pred > 0:
#                 valid_predictions.append(pred)
#                 valid_weights.append(weight)
        
#         if not valid_predictions:
#             return 10, 5  # Fallback
        
#         valid_weights = np.array(valid_weights)
#         valid_weights /= valid_weights.sum()
        
#         # Weighted average
#         weighted_avg = np.average(valid_predictions, weights=valid_weights)
        
#         # Weighted standard deviation for confidence range
#         variance = np.average((np.array(valid_predictions) - weighted_avg) ** 2, weights=valid_weights)
#         std_dev = np.sqrt(variance)
        
#         # Confidence range (1 standard deviation)
#         confidence_range = std_dev
        
#         return weighted_avg, confidence_range
    
#     def _calculate_confidence_range(self, prediction: float, std_dev: float, 
#                                    df: pd.DataFrame) -> Tuple[int, int]:
#         """Calculate confidence interval for prediction"""
#         low = max(1, int(prediction - std_dev))
#         high = int(prediction + std_dev)
        
#         # Convert to minutes
#         low_min = self._candles_to_minutes(low, df)
#         high_min = self._candles_to_minutes(high, df)
        
#         return low_min, high_min
    
#     def _ml_based_prediction(self, df: pd.DataFrame, signal: Dict) -> float:
#         """ML-based prediction using historical patterns"""
#         try:
#             # Extract features
#             features = self._extract_ml_features(df, signal)
            
#             # Load model for this symbol/pattern
#             model_key = f"{signal.get('symbol')}_{signal.get('direction')}"
            
#             if model_key in self.trained_models:
#                 prediction = self.trained_models[model_key].predict([features])[0]
#                 return max(1, prediction)
            
#             return float('inf')
            
#         except Exception:
#             return float('inf')
    
#     def _extract_ml_features(self, df: pd.DataFrame, signal: Dict) -> List[float]:
#         """Extract features for ML model"""
#         features = []
        
#         # Technical features
#         features.append(df['rsi'].iloc[-1] if 'rsi' in df else 50)
#         features.append(df['macd_hist'].iloc[-1] if 'macd_hist' in df else 0)
#         features.append(df['volume_ratio'].iloc[-1] if 'volume_ratio' in df else 1)
        
#         # Volatility features
#         features.append(df['atr'].iloc[-1] / df['close'].iloc[-1] if 'atr' in df else 0.02)
        
#         # Momentum features
#         features.append(df['roc_5'].iloc[-1] if 'roc_5' in df else 0)
#         features.append(df['roc_10'].iloc[-1] if 'roc_10' in df else 0)
        
#         return features
    
#     def _compile_advanced_reasons(self, candles: int, velocity: float, acceleration: float,
#                                   regime: str, congestion: float, momentum: float,
#                                   confidence: float, volume_profile: float,
#                                   range_low: int, range_high: int) -> List[str]:
#         """Compile detailed reasons with ranges"""
#         reasons = []
        
#         # Entry window
#         reasons.append(f"Entry window: {range_low}-{range_high} minutes")
        
#         # Velocity assessment
#         if velocity > 0.03:
#             reasons.append(f"High velocity: {velocity:.2%} per candle")
#         elif velocity > 0.015:
#             reasons.append(f"Moderate velocity: {velocity:.2%} per candle")
#         else:
#             reasons.append(f"Low velocity: {velocity:.2%} per candle")
        
#         # Volume confirmation
#         if volume_profile > 0.7:
#             reasons.append("Strong volume confirmation")
#         elif volume_profile < 0.3:
#             reasons.append("Weak volume - may be slower")
        
#         # Regime context
#         reasons.append(f"{regime} volatility regime")
        
#         # Confidence statement
#         if confidence > 0.7:
#             reasons.append("High confidence in timing")
#         elif confidence < 0.4:
#             reasons.append("Low confidence - wide range expected")
        
#         return reasons[:5]  # Return top 5 reasons
    
#     def _default_prediction(self) -> TimingPrediction:
#         """Return default prediction when analysis fails"""
#         return TimingPrediction(
#             expected_candles_to_entry=5,
#             expected_minutes_to_entry=25,
#             entry_confidence=0.5,
#             entry_confidence_level=TimingConfidence.MODERATE,
#             entry_time_range_low=10,
#             entry_time_range_high=40,
#             expected_candles_to_tp=10,
#             expected_minutes_to_tp=50,
#             tp_confidence=0.35,
#             tp_confidence_level=TimingConfidence.LOW,
#             tp_time_range_low=25,
#             tp_time_range_high=75,
#             avg_candle_speed=0.5,
#             volatility_regime='NORMAL',
#             momentum_score=0.0,
#             congestion_level=0.5,
#             acceleration_factor=0.0,
#             volume_profile_score=0.5,
#             reasons=['Default prediction - insufficient data'],
#             raw_metrics={}
#         )
    






























# entry_timing_predictor.py - ENHANCED VERSION v2.0
"""
Advanced Entry Timing Prediction Engine v2.0
- Multi-model ensemble prediction
- Market regime-based adjustments
- Historical pattern matching
- Volatility-weighted predictions
- Machine learning inspired features
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import logging
from scipy import stats
from collections import deque

EPSILON = 1e-10  # Small value to prevent division by zero

class TimingConfidence(Enum):
    VERY_HIGH = "VERY_HIGH"  # >80% confidence
    HIGH = "HIGH"            # 60-80% confidence
    MODERATE = "MODERATE"    # 40-60% confidence
    LOW = "LOW"              # 20-40% confidence
    VERY_LOW = "VERY_LOW"    # <20% confidence

@dataclass
class TimingPrediction:
    """Complete timing prediction result"""
    # Entry timing
    expected_candles_to_entry: int
    expected_minutes_to_entry: int
    entry_confidence: float
    entry_confidence_level: TimingConfidence
    entry_time_range_low: int  # Minimum minutes expected
    entry_time_range_high: int  # Maximum minutes expected
    
    # Take profit timing
    expected_candles_to_tp: int
    expected_minutes_to_tp: int
    tp_confidence: float
    tp_confidence_level: TimingConfidence
    tp_time_range_low: int
    tp_time_range_high: int
    
    # Detailed metrics
    avg_candle_speed: float  # Average price movement per candle (in ATR %)
    volatility_regime: str
    momentum_score: float
    congestion_level: float  # 0-1, higher means more congested
    acceleration_factor: float  # How fast price is accelerating
    volume_profile_score: float  # Volume confirmation
    
    # Time-based predictions
    estimated_entry_time: Optional[datetime] = None
    estimated_tp_time: Optional[datetime] = None
    
    # Range predictions
    entry_window_start: Optional[datetime] = None
    entry_window_end: Optional[datetime] = None
    tp_window_start: Optional[datetime] = None
    tp_window_end: Optional[datetime] = None
    
    # Reasons for prediction
    reasons: List[str] = None
    
    # Raw data for debugging
    raw_metrics: Dict[str, Any] = None

class EntryTimingPredictor:
    """
    Advanced timing predictor using multiple models and techniques
    """
    
    def __init__(self):
        self.prediction_history = deque(maxlen=1000)
        self.candle_patterns = {}  # Store historical candle patterns
        
        # Advanced parameters
        self.atr_lookback = 20      # For ATR calculation
        self.velocity_lookback = 10  # For price velocity
        self.acceleration_lookback = 5  # For acceleration
        self.pattern_lookback = 50   # For pattern recognition
        self.volume_lookback = 20    # For volume analysis
        
        # Cache for timeframe detection
        self._cached_minutes_per_candle = 5  # Default
        
        logging.info("Advanced EntryTimingPredictor v2.0 initialized")
    
    def predict_entry_timing(self, df: pd.DataFrame, signal: Dict) -> TimingPrediction:
        """
        Predict time until entry and take profit using multiple models
        
        Args:
            df: OHLCV DataFrame
            signal: Signal dictionary with direction, entry_zone, etc.
        
        Returns:
            Complete timing prediction with ranges
        """
        try:
            current_price = float(df['close'].iloc[-1])
            direction = signal.get('direction', 'BUY')
            entry_zone_low = signal.get('entry_zone_low', current_price * 0.99)
            entry_zone_high = signal.get('entry_zone_high', current_price * 1.01)
            take_profit = signal.get('take_profit')
            
            # ===== 1. CALCULATE CORE METRICS =====
            atr = self._calculate_current_atr(df)
            atr_pct = atr / current_price if current_price > 0 else 0.02
            
            # Multiple timeframe velocity
            velocity_5 = self._calculate_price_velocity(df, window=5)
            velocity_10 = self._calculate_price_velocity(df, window=10)
            velocity_20 = self._calculate_price_velocity(df, window=20)
            
            # Acceleration and momentum
            acceleration = self._calculate_price_acceleration(df)
            momentum = self._calculate_momentum_score(df)
            
            # Volatility regime with multiple metrics
            vol_regime = self._detect_volatility_regime(df)
            vol_percentile = self._calculate_volatility_percentile(df)
            
            # Market microstructure
            congestion = self._calculate_congestion(df)
            volume_profile = self._analyze_volume_profile(df)
            bid_ask_imbalance = self._estimate_bid_ask_imbalance(df)
            
            # ===== 2. DISTANCE CALCULATIONS =====
            entry_distance = self._calculate_distance_to_zone(
                current_price, direction, entry_zone_low, entry_zone_high
            )
            
            # If already in zone, entry is immediate
            if entry_distance <= 0:
                entry_candles = 0
                entry_confidence = 0.95
                entry_range_low, entry_range_high = 0, 0
                reasons = ["Price already in entry zone"]
            else:
                # ===== 3. MULTIPLE PREDICTION MODELS =====
                
                # Model 1: ATR-based (reliable base)
                entry_candles_model1 = self._atr_based_prediction(entry_distance, atr, df, vol_regime)
                
                # Model 2: Velocity-based (good for trends)
                entry_candles_model2 = self._velocity_based_prediction(
                    entry_distance, velocity_5, velocity_10, velocity_20
                )
                
                # Model 3: Pattern-based (learns from history)
                entry_candles_model3 = self._pattern_based_prediction(
                    df, direction, entry_distance, vol_regime
                )
                
                # Model 4: Regime-based (adjusts for market type)
                entry_candles_model4 = self._regime_based_prediction(
                    entry_distance, vol_regime, congestion
                )
                
                # Model 5: Volume-weighted (confirmation)
                entry_candles_model5 = self._volume_weighted_prediction(
                    entry_distance, volume_profile, bid_ask_imbalance, vol_regime
                )
                
                # ===== 4. ENSEMBLE WITH ADAPTIVE WEIGHTS =====
                weights = self._calculate_adaptive_weights(
                    vol_regime, momentum, congestion, len(self.prediction_history)
                )
                
                models = [
                    (entry_candles_model1, weights['atr']),
                    (entry_candles_model2, weights['velocity']),
                    (entry_candles_model3, weights['pattern']),
                    (entry_candles_model4, weights['regime']),
                    (entry_candles_model5, weights['volume'])
                ]
                
                entry_candles, confidence_range = self._advanced_ensemble(models)
                entry_candles = max(1, int(round(entry_candles)))
                
                # ===== 5. CALCULATE CONFIDENCE RANGES =====
                entry_range_low, entry_range_high = self._calculate_confidence_range(
                    entry_candles, confidence_range, df
                )
                
                # ===== 6. ENTRY CONFIDENCE =====
                entry_confidence = self._calculate_entry_confidence(
                    entry_candles, velocity_5, congestion, momentum, vol_regime,
                    volume_profile, len(self.prediction_history)
                )
                
                reasons = self._compile_advanced_reasons(
                    entry_candles, velocity_5, acceleration, vol_regime,
                    congestion, momentum, entry_confidence, volume_profile,
                    entry_range_low, entry_range_high
                )
            
            entry_minutes = self._candles_to_minutes(entry_candles, df)
            
            # ===== 7. TAKE PROFIT PREDICTION (if available) =====
            tp_candles = 0
            tp_confidence = 0.5
            tp_range_low, tp_range_high = 0, 0
            
            if take_profit and take_profit > 0:
                tp_distance = abs(take_profit - current_price)
                
                if tp_distance > 0:
                    # Multiple TP models
                    tp_candles_model1 = self._atr_based_prediction(tp_distance, atr, df, vol_regime)
                    tp_candles_model2 = self._velocity_based_prediction(
                        tp_distance, velocity_5, velocity_10, velocity_20
                    )
                    tp_candles_model3 = self._momentum_based_prediction(
                        tp_distance, momentum, atr, vol_regime
                    )
                    
                    tp_models = [
                        (tp_candles_model1, 0.4),
                        (tp_candles_model2, 0.35),
                        (tp_candles_model3, 0.25)
                    ]
                    
                    tp_candles, tp_confidence_range = self._advanced_ensemble(tp_models)
                    tp_candles = max(1, int(round(tp_candles)))
                    tp_range_low, tp_range_high = self._calculate_confidence_range(
                        tp_candles, tp_confidence_range, df
                    )
                    tp_confidence = entry_confidence * 0.7  # TP harder to predict
                    
                    # Adjust based on distance
                    if entry_distance > 0 and tp_distance > entry_distance * 3:
                        tp_confidence *= 0.8  # Far TP = less confidence
            
            tp_minutes = self._candles_to_minutes(tp_candles, df)
            
            # ===== 8. TIME ESTIMATES =====
            now = datetime.now()
            estimated_entry_time = now + timedelta(minutes=entry_minutes) if entry_minutes > 0 else now
            estimated_tp_time = now + timedelta(minutes=tp_minutes) if tp_minutes > 0 else None
            
            entry_window_start = now + timedelta(minutes=entry_range_low) if entry_range_low > 0 else now
            entry_window_end = now + timedelta(minutes=entry_range_high) if entry_range_high > 0 else now
            tp_window_start = now + timedelta(minutes=tp_range_low) if tp_range_low > 0 else None
            tp_window_end = now + timedelta(minutes=tp_range_high) if tp_range_high > 0 else None
            
            # ===== 9. CREATE PREDICTION =====
            prediction = TimingPrediction(
                expected_candles_to_entry=entry_candles,
                expected_minutes_to_entry=entry_minutes,
                entry_confidence=round(entry_confidence, 3),
                entry_confidence_level=self._get_confidence_level(entry_confidence),
                entry_time_range_low=entry_range_low,
                entry_time_range_high=entry_range_high,
                expected_candles_to_tp=tp_candles,
                expected_minutes_to_tp=tp_minutes,
                tp_confidence=round(tp_confidence, 3),
                tp_confidence_level=self._get_confidence_level(tp_confidence),
                tp_time_range_low=tp_range_low,
                tp_time_range_high=tp_range_high,
                avg_candle_speed=round(atr_pct * 100, 2),
                volatility_regime=vol_regime,
                momentum_score=round(momentum, 3),
                congestion_level=round(congestion, 3),
                acceleration_factor=round(acceleration, 4),
                volume_profile_score=round(volume_profile, 3),
                estimated_entry_time=estimated_entry_time,
                estimated_tp_time=estimated_tp_time,
                entry_window_start=entry_window_start,
                entry_window_end=entry_window_end,
                tp_window_start=tp_window_start,
                tp_window_end=tp_window_end,
                reasons=reasons,
                raw_metrics={
                    'velocity_5': velocity_5,
                    'velocity_10': velocity_10,
                    'velocity_20': velocity_20,
                    'acceleration': acceleration,
                    'atr_pct': atr_pct,
                    'entry_distance': entry_distance,
                    'volume_profile': volume_profile,
                    'bid_ask_imbalance': bid_ask_imbalance,
                    'atr': atr
                }
            )
            
            # Store for learning
            self.prediction_history.append({
                'timestamp': now,
                'prediction': prediction,
                'actual': None  # Will be filled by performance tracker
            })
            
            return prediction
            
        except Exception as e:
            logging.error(f"Error in predict_entry_timing: {e}")
            return self._intelligent_fallback_prediction(df, signal)
    
    def _calculate_current_atr(self, df: pd.DataFrame) -> float:
        """Calculate current ATR with smoothing"""
        try:
            if 'atr' in df.columns:
                # Use ATR with exponential smoothing
                atr_values = df['atr'].values[-self.atr_lookback:]
                if len(atr_values) > 0:
                    # Give more weight to recent ATR
                    weights = np.exp(np.linspace(0, 1, len(atr_values)))
                    weights /= weights.sum()
                    return float(np.average(atr_values, weights=weights))
            
            # Calculate ATR manually if not present
            if len(df) >= 14:
                high = df['high'].values[-14:]
                low = df['low'].values[-14:]
                close_prev = df['close'].values[-15:-1]
                
                tr = np.maximum(high - low, 
                               np.abs(high - close_prev),
                               np.abs(low - close_prev))
                return float(np.mean(tr))
                
            return float(df['close'].iloc[-1]) * 0.02
        except:
            return float(df['close'].iloc[-1]) * 0.02
    
    def _calculate_price_velocity(self, df: pd.DataFrame, window: int = 10) -> float:
        """
        Calculate price velocity over specific window
        Returns average % change per candle
        """
        try:
            if len(df) < window + 1:
                return 0.01
            
            closes = df['close'].values[-window-1:]
            changes = np.diff(closes) / (closes[:-1] + EPSILON)
            
            # Exponential weighting (more recent = higher weight)
            weights = np.exp(np.linspace(0, 1, len(changes)))
            weights /= weights.sum()
            
            velocity = float(np.average(np.abs(changes), weights=weights))
            return max(0.001, min(0.2, velocity))  # Cap between 0.1% and 20%
            
        except Exception:
            return 0.01
    
    def _calculate_price_acceleration(self, df: pd.DataFrame) -> float:
        """
        Calculate price acceleration (change in velocity)
        Positive = speeding up, Negative = slowing down
        """
        try:
            if len(df) < self.acceleration_lookback * 2:
                return 0.0
            
            # Calculate velocities for different periods
            vel_recent = []
            vel_older = []
            
            for i in range(3):  # Last 3 candles
                if len(df) > i + 2:
                    change_recent = abs(df['close'].iloc[-1-i] - df['close'].iloc[-2-i]) / (df['close'].iloc[-2-i] + EPSILON)
                    vel_recent.append(change_recent)
                    
                    if len(df) > i + 7:
                        change_older = abs(df['close'].iloc[-4-i] - df['close'].iloc[-5-i]) / (df['close'].iloc[-5-i] + EPSILON)
                        vel_older.append(change_older)
            
            if vel_recent and vel_older:
                avg_recent = np.mean(vel_recent)
                avg_older = np.mean(vel_older)
                acceleration = (avg_recent - avg_older) / 3  # Normalize
                return float(np.clip(acceleration, -0.05, 0.05))
            
            return 0.0
            
        except Exception:
            return 0.0
    
    def _calculate_volatility_percentile(self, df: pd.DataFrame) -> float:
        """Calculate where current volatility ranks historically"""
        try:
            if len(df) < 50:
                return 0.5
            
            returns = df['close'].pct_change().dropna()
            hist_vol = returns.rolling(20).std().dropna()
            if len(hist_vol) > 0:
                current_vol = hist_vol.iloc[-1]
                percentile = stats.percentileofscore(hist_vol, current_vol) / 100
                return percentile
            
            return 0.5
            
        except Exception:
            return 0.5
    
    def _detect_volatility_regime(self, df: pd.DataFrame) -> str:
        """
        Detect current volatility regime using multiple metrics
        Returns: 'VERY_LOW', 'LOW', 'NORMAL', 'HIGH', 'VERY_HIGH'
        """
        try:
            if len(df) < 50:
                # With limited data, use recent ATR vs price
                if len(df) >= 14:
                    atr = self._calculate_current_atr(df)
                    atr_pct = atr / df['close'].iloc[-1]
                    
                    if atr_pct > 0.04:
                        return 'HIGH'
                    elif atr_pct > 0.02:
                        return 'NORMAL'
                    else:
                        return 'LOW'
                return 'NORMAL'
            
            # Use volatility percentile
            vol_percentile = self._calculate_volatility_percentile(df)
            
            if vol_percentile < 0.1:
                return 'VERY_LOW'
            elif vol_percentile < 0.25:
                return 'LOW'
            elif vol_percentile < 0.75:
                return 'NORMAL'
            elif vol_percentile < 0.9:
                return 'HIGH'
            else:
                return 'VERY_HIGH'
                
        except Exception:
            return 'NORMAL'
    
    def _calculate_congestion(self, df: pd.DataFrame) -> float:
        """
        Calculate market congestion (0-1)
        Higher values = more congested/ranging
        """
        try:
            if len(df) < 20:
                return 0.3
            
            # Calculate price efficiency ratio for multiple windows
            windows = [10, 20, 30]
            congestion_scores = []
            
            for window in windows:
                if len(df) >= window:
                    closes = df['close'].values[-window:]
                    total_move = abs(closes[-1] - closes[0])
                    total_path = sum(abs(np.diff(closes)))
                    
                    if total_path > EPSILON:
                        efficiency = total_move / total_path
                        congestion_scores.append(1 - min(1, efficiency))
            
            if congestion_scores:
                # Use median of different windows
                congestion = np.median(congestion_scores)
                return float(np.clip(congestion, 0, 1))
            
            return 0.5
            
        except Exception:
            return 0.5
    
    def _calculate_momentum_score(self, df: pd.DataFrame) -> float:
        """
        Calculate momentum score (-1 to 1)
        Positive = bullish momentum, Negative = bearish momentum
        """
        try:
            if len(df) < 20:
                return 0.0
            
            # Multiple timeframe momentum
            mom_5 = (df['close'].iloc[-1] / df['close'].iloc[-5] - 1) if len(df) >= 5 else 0
            mom_10 = (df['close'].iloc[-1] / df['close'].iloc[-10] - 1) if len(df) >= 10 else 0
            mom_20 = (df['close'].iloc[-1] / df['close'].iloc[-20] - 1) if len(df) >= 20 else 0
            
            # Volume momentum if available
            vol_momentum = 0
            if 'volume' in df.columns and len(df) >= 10:
                vol_ratio = df['volume'].iloc[-5:].mean() / (df['volume'].iloc[-10:-5].mean() + EPSILON)
                vol_momentum = min(0.3, (vol_ratio - 1) * 0.5)
            
            # Weighted score
            score = mom_5 * 0.5 + mom_10 * 0.3 + mom_20 * 0.2 + vol_momentum
            
            # Normalize to -1 to 1
            return float(np.clip(score * 8, -1, 1))
            
        except Exception:
            return 0.0
    
    def _analyze_volume_profile(self, df: pd.DataFrame) -> float:
        """Analyze volume profile for timing confidence"""
        try:
            if len(df) < 20 or 'volume' not in df.columns:
                return 0.5
            
            recent_volume = df['volume'].iloc[-5:].mean()
            avg_volume = df['volume'].iloc[-20:].mean()
            volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1
            
            # Higher volume = more confident movement
            return min(1.0, volume_ratio / 2)
            
        except Exception:
            return 0.5
    
    def _estimate_bid_ask_imbalance(self, df: pd.DataFrame) -> float:
        """Estimate bid-ask imbalance from OHLCV"""
        try:
            if len(df) < 10 or 'volume' not in df.columns:
                return 0
            
            up_volume = df[df['close'] > df['open']]['volume'].sum()
            down_volume = df[df['close'] < df['open']]['volume'].sum()
            total = up_volume + down_volume
            
            if total > 0:
                return (up_volume - down_volume) / total
            return 0
            
        except Exception:
            return 0
    
    def _calculate_distance_to_zone(self, price: float, direction: str,
                                   zone_low: float, zone_high: float) -> float:
        """
        Calculate distance to entry zone
        Returns 0 if already in zone
        """
        if zone_low <= price <= zone_high:
            return 0.0
        
        if direction == 'BUY':
            # Need price to go down to zone
            return max(0, price - zone_high)
        else:
            # Need price to go up to zone
            return max(0, zone_low - price)
    
    def _velocity_based_prediction(self, distance: float, v5: float, v10: float, v20: float) -> float:
        """Multi-timespan velocity prediction"""
        if distance <= 0:
            return 0
        
        # Weighted average of different timeframes
        velocity = v5 * 0.5 + v10 * 0.3 + v20 * 0.2
        
        if velocity <= EPSILON:
            return float('inf')
        
        distance_pct = distance / 100
        candles = distance_pct / velocity
        
        return max(1, candles)
    
    def _atr_based_prediction(self, distance: float, atr: float, df: pd.DataFrame, regime: str) -> float:
        """Predict candles based on ATR and recent candle patterns with fallback"""
        if distance <= 0 or atr <= 0:
            return 0
        
        # Calculate average candles to move 1 ATR
        if len(df) >= 20:
            moves = []
            for i in range(1, 20):
                if len(df) > i:
                    move = abs(df['close'].iloc[-i] - df['close'].iloc[-i-1])
                    if move > 0:
                        moves.append(move / atr)
            
            if moves:
                # Use percentile to avoid outliers
                avg_atr_per_candle = np.percentile(moves, 60)
                if avg_atr_per_candle > 0:
                    candles = (distance / atr) / avg_atr_per_candle
                    if candles < 100:
                        return max(1, candles)
        
        # Fallback: use regime-based with ATR
        atr_per_candle = {
            'VERY_LOW': 0.2,
            'LOW': 0.35,
            'NORMAL': 0.5,
            'HIGH': 0.8,
            'VERY_HIGH': 1.2
        }.get(regime, 0.5)
        
        return max(1, (distance / atr) / atr_per_candle)
    
    def _pattern_based_prediction(self, df: pd.DataFrame, direction: str, 
                                 distance: float, regime: str) -> float:
        """
        Predict using historical pattern recognition
        Looks for similar setups and how long they took
        """
        try:
            if len(df) < self.pattern_lookback:
                return float('inf')
            
            # Get recent pattern (last 10 candles)
            recent_pattern = df['close'].values[-10:]
            
            # Look for similar patterns in history
            similar_times = []
            distances_matched = []
            
            for i in range(len(df) - 20, 10, -1):
                historical_pattern = df['close'].values[i-10:i]
                
                # Calculate pattern similarity (correlation)
                if len(historical_pattern) == 10 and len(recent_pattern) == 10:
                    try:
                        corr = np.corrcoef(recent_pattern, historical_pattern)[0, 1]
                        if not np.isnan(corr) and corr > 0.7:  # Similar pattern
                            # Check subsequent movement
                            subsequent = df['close'].values[i:i+30]
                            if len(subsequent) >= 5:
                                start_price = subsequent[0]
                                max_move = 0
                                candles_to_move = 30
                                
                                for j, price in enumerate(subsequent):
                                    move = abs(price - start_price)
                                    if move >= distance:
                                        max_move = move
                                        candles_to_move = j
                                        break
                                
                                if max_move >= distance * 0.8:
                                    similar_times.append(candles_to_move)
                                    distances_matched.append(max_move)
                    except:
                        continue
            
            if similar_times:
                if distances_matched:
                    weights = [min(1, d / distance) for d in distances_matched]
                    weighted_avg = np.average(similar_times, weights=weights)
                    return max(1, weighted_avg)
                return max(1, np.median(similar_times))
            
            return float('inf')
            
        except Exception:
            return float('inf')
    
    def _regime_based_prediction(self, distance: float, regime: str, congestion: float = 0.5) -> float:
        """Adjust prediction based on volatility regime and congestion"""
        # Base assumption: different for each regime
        base_velocity = {
            'VERY_LOW': 0.001,   # 0.1% per candle
            'LOW': 0.002,         # 0.2% per candle
            'NORMAL': 0.004,      # 0.4% per candle
            'HIGH': 0.008,        # 0.8% per candle
            'VERY_HIGH': 0.015    # 1.5% per candle
        }.get(regime, 0.004)
        
        # Adjust for congestion (congested markets move slower)
        congestion_factor = 1.0 + (congestion * 0.5)  # Up to 50% slower
        
        distance_pct = distance / 100
        base_candles = distance_pct / base_velocity * congestion_factor
        
        return max(1, base_candles)
    
    def _volume_weighted_prediction(self, distance: float, volume_profile: float,
                                   bid_ask_imbalance: float, regime: str) -> float:
        """Volume-weighted prediction"""
        if distance <= 0:
            return 0
        
        # Start with regime-based
        base = self._regime_based_prediction(distance, regime, 0.5)
        
        # Adjust based on volume
        if volume_profile > 0.7:
            base *= 0.8  # Strong volume = faster
        elif volume_profile < 0.3:
            base *= 1.3  # Weak volume = slower
        
        # Adjust for imbalance
        if abs(bid_ask_imbalance) > 0.3:
            base *= 0.9  # Strong imbalance = faster
        
        return max(1, base)
    
    def _momentum_based_prediction(self, distance: float, momentum: float, atr: float, regime: str) -> float:
        """Predict TP timing using momentum with fallback"""
        if distance <= 0:
            return 0
        
        # Strong momentum = fewer candles
        momentum_factor = 1.0 - min(0.7, abs(momentum) * 0.4)
        
        # Base on ATR with regime adjustment
        atr_per_candle = {
            'VERY_LOW': 0.2,
            'LOW': 0.35,
            'NORMAL': 0.5,
            'HIGH': 0.8,
            'VERY_HIGH': 1.2
        }.get(regime, 0.5)
        
        base_candles = (distance / max(atr, EPSILON)) / atr_per_candle
        return max(1, base_candles * momentum_factor)
    
    def _calculate_adaptive_weights(self, vol_regime: str, momentum: float,
                                   congestion: float, history_size: int) -> Dict[str, float]:
        """Dynamically adjust model weights based on conditions"""
        weights = {
            'atr': 0.25,
            'velocity': 0.25,
            'pattern': 0.20,
            'regime': 0.15,
            'volume': 0.15
        }
        
        # Adjust for volatility
        if vol_regime in ['HIGH', 'VERY_HIGH']:
            weights['velocity'] += 0.1
            weights['atr'] -= 0.05
            weights['pattern'] -= 0.05
        elif vol_regime in ['LOW', 'VERY_LOW']:
            weights['pattern'] += 0.1
            weights['velocity'] -= 0.05
            weights['regime'] += 0.05
        
        # Adjust for momentum
        if abs(momentum) > 0.5:
            weights['velocity'] += 0.1
            weights['regime'] -= 0.05
            weights['pattern'] -= 0.05
        
        # Adjust for congestion
        if congestion > 0.7:
            weights['pattern'] += 0.1
            weights['velocity'] -= 0.1
            weights['volume'] += 0.05
        
        # Ensure all weights are non-negative
        for key in weights:
            weights[key] = max(0, weights[key])
        
        # Normalize
        total = sum(weights.values())
        if total > 0:
            for key in weights:
                weights[key] /= total
        
        return weights
    
    def _advanced_ensemble(self, models: List[Tuple[float, float]]) -> Tuple[float, float]:
        """
        Advanced ensemble with confidence range
        Returns: (prediction, confidence_range)
        """
        valid_predictions = []
        valid_weights = []
        
        for pred, weight in models:
            if pred != float('inf') and pred > 0 and weight > 0:
                valid_predictions.append(pred)
                valid_weights.append(weight)
        
        if not valid_predictions:
            return 10, 5  # Fallback
        
        valid_weights = np.array(valid_weights)
        valid_weights = valid_weights / valid_weights.sum()
        
        # Weighted average
        weighted_avg = np.average(valid_predictions, weights=valid_weights)
        
        # Weighted standard deviation for confidence range
        variance = np.average((np.array(valid_predictions) - weighted_avg) ** 2, weights=valid_weights)
        std_dev = np.sqrt(variance)
        
        # Confidence range (1 standard deviation)
        confidence_range = std_dev
        
        return weighted_avg, confidence_range
    
    def _calculate_confidence_range(self, prediction: float, std_dev: float, 
                                   df: pd.DataFrame) -> Tuple[int, int]:
        """Calculate confidence interval for prediction"""
        low = max(1, int(prediction - std_dev))
        high = max(low + 1, int(prediction + std_dev))
        
        # Convert to minutes
        low_min = self._candles_to_minutes(low, df)
        high_min = self._candles_to_minutes(high, df)
        
        return low_min, high_min
    
    def _calculate_entry_confidence(self, candles: float, velocity: float,
                                   congestion: float, momentum: float,
                                   regime: str, volume_profile: float,
                                   history_size: int) -> float:
        """Calculate confidence in entry timing prediction"""
        confidence = 0.5  # Base
        
        # Factor 1: Velocity (higher velocity = more confidence)
        if velocity > 0.02:
            confidence += 0.15
        elif velocity > 0.01:
            confidence += 0.1
        elif velocity < 0.002:
            confidence -= 0.1
        
        # Factor 2: Congestion (lower congestion = more confidence)
        if congestion < 0.3:
            confidence += 0.15
        elif congestion < 0.5:
            confidence += 0.1
        elif congestion > 0.7:
            confidence -= 0.15
        
        # Factor 3: Momentum (strong momentum = more confidence)
        if abs(momentum) > 0.5:
            confidence += 0.15
        elif abs(momentum) > 0.2:
            confidence += 0.1
        elif abs(momentum) < 0.1:
            confidence -= 0.1
        
        # Factor 4: Regime
        if regime in ['HIGH', 'VERY_HIGH']:
            confidence += 0.1
        elif regime in ['VERY_LOW']:
            confidence -= 0.1
        
        # Factor 5: Volume
        if volume_profile > 0.7:
            confidence += 0.1
        elif volume_profile < 0.3:
            confidence -= 0.1
        
        # Factor 6: Prediction reasonableness
        if 1 <= candles <= 5:
            confidence += 0.15
        elif 6 <= candles <= 15:
            confidence += 0.1
        elif 16 <= candles <= 30:
            confidence += 0.05
        elif candles > 50:
            confidence -= 0.2
        
        # Factor 7: Historical data
        if history_size < 20:
            confidence -= 0.1  # Less data = less confidence
        
        # Factor 8: Already in zone
        if candles == 0:
            confidence = 0.95
        
        return float(np.clip(confidence, 0.1, 0.95))
    
    def _get_confidence_level(self, confidence: float) -> TimingConfidence:
        """Convert confidence score to enum"""
        if confidence >= 0.8:
            return TimingConfidence.VERY_HIGH
        elif confidence >= 0.6:
            return TimingConfidence.HIGH
        elif confidence >= 0.4:
            return TimingConfidence.MODERATE
        elif confidence >= 0.2:
            return TimingConfidence.LOW
        else:
            return TimingConfidence.VERY_LOW
    
    def _candles_to_minutes(self, candles: int, df: pd.DataFrame) -> int:
        """Convert candles to minutes based on actual timeframe"""
        try:
            if len(df) > 1:
                # Infer timeframe from index
                interval = df.index[-1] - df.index[-2]
                minutes_per_candle = interval.total_seconds() / 60
                self._cached_minutes_per_candle = minutes_per_candle
                return int(candles * minutes_per_candle)
        except:
            pass
        
        # Use cached value or default (5 minutes)
        return int(candles * self._cached_minutes_per_candle)
    
    def _compile_advanced_reasons(self, candles: int, velocity: float, acceleration: float,
                                  regime: str, congestion: float, momentum: float,
                                  confidence: float, volume_profile: float,
                                  range_low: int, range_high: int) -> List[str]:
        """Compile detailed reasons with ranges"""
        reasons = []
        
        # Entry timing
        if candles == 0:
            reasons.append("Price already in entry zone")
        elif candles <= 3:
            reasons.append(f"Very quick entry expected (~{candles} candles)")
        elif candles <= 8:
            reasons.append(f"Quick entry expected (~{candles} candles)")
        elif candles <= 15:
            reasons.append(f"Moderate entry timing (~{candles} candles)")
        elif candles <= 30:
            reasons.append(f"Slow entry expected (~{candles} candles)")
        else:
            reasons.append(f"Very slow entry expected (~{candles} candles)")
        
        # Entry window
        reasons.append(f"Entry window: {range_low}-{range_high} minutes")
        
        # Velocity assessment
        if velocity > 0.03:
            reasons.append(f"High velocity: {velocity:.2%} per candle")
        elif velocity > 0.015:
            reasons.append(f"Moderate velocity: {velocity:.2%} per candle")
        else:
            reasons.append(f"Low velocity: {velocity:.2%} per candle")
        
        # Volume confirmation
        if volume_profile > 0.7:
            reasons.append("Strong volume confirmation")
        elif volume_profile < 0.3:
            reasons.append("Weak volume - may be slower")
        
        # Regime context
        regime_descriptions = {
            'VERY_LOW': 'Very low volatility',
            'LOW': 'Low volatility',
            'NORMAL': 'Normal volatility',
            'HIGH': 'High volatility',
            'VERY_HIGH': 'Very high volatility'
        }
        reasons.append(regime_descriptions.get(regime, f"{regime} volatility"))
        
        # Congestion
        if congestion > 0.7:
            reasons.append("Highly congested (slow movement)")
        elif congestion < 0.3:
            reasons.append("Trending conditions (efficient movement)")
        
        # Momentum
        if momentum > 0.3:
            reasons.append("Strong bullish momentum")
        elif momentum < -0.3:
            reasons.append("Strong bearish momentum")
        
        # Confidence statement
        confidence_level = self._get_confidence_level(confidence)
        reasons.append(f"Confidence: {confidence_level.value}")
        
        return reasons[:6]  # Return top 6 reasons
    
    def _intelligent_fallback_prediction(self, df: pd.DataFrame, signal: Dict) -> TimingPrediction:
        """
        Intelligent fallback when main prediction fails
        Uses available data to make reasonable estimate
        """
        try:
            current_price = float(df['close'].iloc[-1])
            direction = signal.get('direction', 'BUY')
            entry_zone_low = signal.get('entry_zone_low', current_price * 0.99)
            entry_zone_high = signal.get('entry_zone_high', current_price * 1.01)
            take_profit = signal.get('take_profit')
            
            # Calculate what we can
            atr = self._calculate_current_atr(df)
            atr_pct = atr / current_price if current_price > 0 else 0.02
            
            # Detect regime
            regime = self._detect_volatility_regime(df)
            congestion = self._calculate_congestion(df)
            volume_profile = self._analyze_volume_profile(df)
            
            # Calculate distance
            entry_distance = self._calculate_distance_to_zone(
                current_price, direction, entry_zone_low, entry_zone_high
            )
            
            # Use regime-based prediction for entry
            entry_candles = self._regime_based_prediction(entry_distance, regime, congestion)
            entry_candles = max(0, int(round(entry_candles)))
            entry_minutes = self._candles_to_minutes(entry_candles, df)
            
            # Entry confidence (lower for fallback)
            entry_confidence = 0.4
            
            # TP prediction
            tp_candles = 0
            tp_confidence = 0.3
            tp_range_low, tp_range_high = 0, 0
            
            if take_profit and take_profit > 0:
                tp_distance = abs(take_profit - current_price)
                tp_candles = self._regime_based_prediction(tp_distance, regime, congestion)
                tp_candles = max(1, int(round(tp_candles)))
                tp_confidence = 0.25
                tp_range_low = int(tp_candles * 0.7)
                tp_range_high = int(tp_candles * 1.3)
            
            tp_minutes = self._candles_to_minutes(tp_candles, df)
            
            # Time estimates
            now = datetime.now()
            estimated_entry_time = now + timedelta(minutes=entry_minutes) if entry_minutes > 0 else now
            estimated_tp_time = now + timedelta(minutes=tp_minutes) if tp_minutes > 0 else None
            
            entry_range_low = max(1, int(entry_candles * 0.7))
            entry_range_high = int(entry_candles * 1.3)
            
            reasons = [
                f"Fallback prediction using {regime} volatility regime",
                f"Market congestion: {congestion:.1%}",
                "Limited data for full analysis"
            ]
            
            return TimingPrediction(
                expected_candles_to_entry=entry_candles,
                expected_minutes_to_entry=entry_minutes,
                entry_confidence=entry_confidence,
                entry_confidence_level=self._get_confidence_level(entry_confidence),
                entry_time_range_low=self._candles_to_minutes(entry_range_low, df),
                entry_time_range_high=self._candles_to_minutes(entry_range_high, df),
                expected_candles_to_tp=tp_candles,
                expected_minutes_to_tp=tp_minutes,
                tp_confidence=tp_confidence,
                tp_confidence_level=self._get_confidence_level(tp_confidence),
                tp_time_range_low=self._candles_to_minutes(tp_range_low, df) if tp_range_low > 0 else 0,
                tp_time_range_high=self._candles_to_minutes(tp_range_high, df) if tp_range_high > 0 else 0,
                avg_candle_speed=round(atr_pct * 100, 2),
                volatility_regime=regime,
                momentum_score=0.0,
                congestion_level=round(congestion, 3),
                acceleration_factor=0.0,
                volume_profile_score=round(volume_profile, 3),
                estimated_entry_time=estimated_entry_time,
                estimated_tp_time=estimated_tp_time,
                entry_window_start=now + timedelta(minutes=self._candles_to_minutes(entry_range_low, df)),
                entry_window_end=now + timedelta(minutes=self._candles_to_minutes(entry_range_high, df)),
                tp_window_start=now + timedelta(minutes=self._candles_to_minutes(tp_range_low, df)) if tp_range_low > 0 else None,
                tp_window_end=now + timedelta(minutes=self._candles_to_minutes(tp_range_high, df)) if tp_range_high > 0 else None,
                reasons=reasons,
                raw_metrics={'fallback': True, 'regime': regime}
            )
            
        except Exception as e:
            logging.error(f"Even fallback failed: {e}")
            return self._default_prediction()
    
    def _default_prediction(self) -> TimingPrediction:
        """Return default prediction when all else fails"""
        now = datetime.now()
        return TimingPrediction(
            expected_candles_to_entry=5,
            expected_minutes_to_entry=25,
            entry_confidence=0.3,
            entry_confidence_level=TimingConfidence.LOW,
            entry_time_range_low=10,
            entry_time_range_high=40,
            expected_candles_to_tp=10,
            expected_minutes_to_tp=50,
            tp_confidence=0.2,
            tp_confidence_level=TimingConfidence.VERY_LOW,
            tp_time_range_low=25,
            tp_time_range_high=75,
            avg_candle_speed=0.5,
            volatility_regime='NORMAL',
            momentum_score=0.0,
            congestion_level=0.5,
            acceleration_factor=0.0,
            volume_profile_score=0.5,
            estimated_entry_time=now + timedelta(minutes=25),
            estimated_tp_time=now + timedelta(minutes=50),
            entry_window_start=now + timedelta(minutes=10),
            entry_window_end=now + timedelta(minutes=40),
            tp_window_start=now + timedelta(minutes=25),
            tp_window_end=now + timedelta(minutes=75),
            reasons=['Default prediction - analysis failed'],
            raw_metrics={}
        )