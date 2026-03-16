# # signal_model.py
# from dataclasses import dataclass, field
# from typing import List, Dict, Optional, Any
# from datetime import datetime
# from enum import Enum

# class SignalStatus(Enum):
#     RAW = "raw"
#     TECHNICAL_PASSED = "technical_passed"
#     MTF_PASSED = "mtf_passed"
#     SMART_MONEY_PASSED = "smart_money_passed"
#     LIGHT_CONFIRM_PASSED = "light_confirm_passed"
#     RISK_PASSED = "risk_passed"
#     TIMING_PASSED = "timing_passed"
#     FINAL = "final"
#     REJECTED = "rejected"
#     EXECUTED = "executed"
#     EXPIRED = "expired"

# class EntryType(Enum):
#     LIMIT = "limit"
#     MARKET = "market"
#     STOP = "stop"

# @dataclass
# class Signal:
#     # Core identifiers
#     symbol: str
#     timeframe: str
#     direction: str  # 'BUY' or 'SELL'
#     timestamp: datetime = field(default_factory=datetime.now)
    
#     # Stage 2 - Technical
#     technical_score: float = 0.0
#     technical_reasons: List[str] = field(default_factory=list)
#     strategy_confirmed: str = ""  # Name of strategy that generated this
    
#     # Stage 3 - MTF
#     mtf_score: float = 0.0
#     htf_trend: str = "NEUTRAL"
#     trend_alignment: str = "NEUTRAL"
    
#     # Stage 4 - Smart Money
#     smart_money_score: float = 0.0
#     liquidity_sweep: Optional[Dict] = None
#     orderflow_bias: str = "NEUTRAL"
    
#     # Stage 5 - Light Confirmations
#     cross_asset_score: float = 0.0
#     funding_oi_score: float = 0.0
#     sentiment_score: float = 0.0
    
#     # Stage 6 - Risk (DYNAMIC)
#     entry_zone_low: Optional[float] = None
#     entry_zone_high: Optional[float] = None
#     entry_type: EntryType = EntryType.LIMIT
#     stop_loss: Optional[float] = None
#     take_profit: Optional[float] = None
#     risk_reward_ratio: float = 0.0
#     position_size: float = 0.0  # Position size in units
#     position_value: float = 0.0  # Position value in USD
#     risk_amount: float = 0.0     # Risk amount in USD
    
#     # Stage 7 - Timing Predictor
#     expected_candles_to_entry: int = 0
#     expected_minutes_to_entry: int = 0
#     expected_time_to_tp: int = 0  # minutes
    
#     # Stage 8 - Final Scoring
#     probability: float = 0.0
#     confidence_level: float = 0.0
#     final_score: float = 0.0
#     signal_grade: str = "N/A"  # ADD THIS
#     edge_persistence: float = 0.0  # ADD THIS
#     warning_flags: List[str] = field(default_factory=list)
#     confirmation_reasons: List[str] = field(default_factory=list)
    
#     # Stage 9 - Validation
#     status: SignalStatus = SignalStatus.RAW
#     validation_errors: List[str] = field(default_factory=list)
    
#     # Metadata
#     volatility_state: str = "NORMAL"
#     market_regime: str = "UNKNOWN"
#     cooldown_until: Optional[datetime] = None
    
#     def to_dict(self) -> Dict[str, Any]:
#         """Convert to dictionary for JSON serialization"""
#         result = {}
#         for key, value in self.__dict__.items():
#             if isinstance(value, datetime):
#                 result[key] = value.isoformat()
#             elif isinstance(value, Enum):
#                 result[key] = value.value
#             elif isinstance(value, list):
#                 result[key] = [str(v) if isinstance(v, Enum) else v for v in value]
#             else:
#                 result[key] = value
#         return result
    
#     @classmethod
#     def from_dict(cls, data: Dict[str, Any]) -> 'Signal':
#         """Create Signal from dictionary"""
#         # Handle enum fields
#         if 'status' in data and isinstance(data['status'], str):
#             data['status'] = SignalStatus(data['status'])
#         if 'entry_type' in data and isinstance(data['entry_type'], str):
#             data['entry_type'] = EntryType(data['entry_type'])
#         if 'timestamp' in data and isinstance(data['timestamp'], str):
#             data['timestamp'] = datetime.fromisoformat(data['timestamp'])
#         if 'cooldown_until' in data and isinstance(data['cooldown_until'], str):
#             data['cooldown_until'] = datetime.fromisoformat(data['cooldown_until'])
        
#         return cls(**data)                        





# signal_model.py
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum

class SignalStatus(Enum):
    RAW = "raw"
    TECHNICAL_PASSED = "technical_passed"
    MTF_PASSED = "mtf_passed"
    SMART_MONEY_PASSED = "smart_money_passed"
    LIGHT_CONFIRM_PASSED = "light_confirm_passed"
    RISK_PASSED = "risk_passed"
    TIMING_PASSED = "timing_passed"
    FINAL = "final"
    REJECTED = "rejected"
    EXECUTED = "executed"
    EXPIRED = "expired"

class EntryType(Enum):
    LIMIT = "limit"
    MARKET = "market"
    STOP = "stop"

@dataclass
class Signal:
    # Core identifiers
    symbol: str
    timeframe: str
    direction: str  # 'BUY' or 'SELL'
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Stage 2 - Technical
    technical_score: float = 0.0
    technical_reasons: List[str] = field(default_factory=list)
    strategy_confirmed: str = ""  # Name of strategy that generated this
    
    # Stage 3 - MTF
    mtf_score: float = 0.0
    htf_trend: str = "NEUTRAL"
    trend_alignment: str = "NEUTRAL"
    
    # Stage 4 - Smart Money
    smart_money_score: float = 0.0
    liquidity_sweep: Optional[Dict] = None
    orderflow_bias: str = "NEUTRAL"
    
    # Stage 5 - Light Confirmations
    cross_asset_score: float = 0.0
    funding_oi_score: float = 0.0
    sentiment_score: float = 0.0
    
    # Stage 6 - Risk (DYNAMIC)
    entry_zone_low: Optional[float] = None
    entry_zone_high: Optional[float] = None
    entry_type: EntryType = EntryType.LIMIT
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    risk_reward_ratio: float = 0.0
    position_size: float = 0.0  # Position size in units
    position_value: float = 0.0  # Position value in USD
    risk_amount: float = 0.0     # Risk amount in USD
    
    # Stage 7 - Timing Predictor
    expected_candles_to_entry: int = 0
    expected_minutes_to_entry: int = 0
    expected_time_to_tp: int = 0  # minutes
    
    # Stage 8 - Final Scoring
    probability: float = 0.0
    confidence_level: float = 0.0
    final_score: float = 0.0
    signal_grade: str = "N/A"
    edge_persistence: float = 0.0
    warning_flags: List[str] = field(default_factory=list)
    confirmation_reasons: List[str] = field(default_factory=list)
    
    # Stage 9 - Validation
    status: SignalStatus = SignalStatus.RAW
    validation_errors: List[str] = field(default_factory=list)
    
    # Stage 11 - Performance Tracking (ADD THIS)
    metadata: Dict[str, Any] = field(default_factory=dict)  # ← ADD THIS LINE
    
    # Metadata
    volatility_state: str = "NORMAL"
    market_regime: str = "UNKNOWN"
    cooldown_until: Optional[datetime] = None
    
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
    def from_dict(cls, data: Dict[str, Any]) -> 'Signal':
        """Create Signal from dictionary"""
        # Handle enum fields
        if 'status' in data and isinstance(data['status'], str):
            data['status'] = SignalStatus(data['status'])
        if 'entry_type' in data and isinstance(data['entry_type'], str):
            data['entry_type'] = EntryType(data['entry_type'])
        if 'timestamp' in data and isinstance(data['timestamp'], str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        if 'cooldown_until' in data and isinstance(data['cooldown_until'], str):
            data['cooldown_until'] = datetime.fromisoformat(data['cooldown_until'])
        # metadata is already a dict, no conversion needed
        
        return cls(**data)