import pandas as pd
import numpy as np
import ta
from scipy.stats import binned_statistic
from typing import Tuple, List, Dict, Optional
from config import Config

# Add EPSILON to prevent division by zero
EPSILON = 1e-10

class TechnicalAnalyzer:
    def __init__(self):
        self.atr_window = Config.ATR_WINDOW

    def calculate_all_indicators(self, df: pd.DataFrame, symbol: str = '') -> pd.DataFrame:
        if df is None or df.empty or len(df) < 10:
            return pd.DataFrame() if df is None else df

        df = df.copy()

        # ===== CORE INDICATORS =====
        
        # ATR
        try:
            df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=self.atr_window).average_true_range()
        except Exception:
            df['atr'] = df['close'] * 0.02

        # RSI
        try:
            df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        except Exception:
            df['rsi'] = 50.0

        # MACD - requires 26 candles
        if len(df) >= 26:
            try:
                macd = ta.trend.MACD(df['close'], window_fast=12, window_slow=26, window_sign=9)
                df['macd'] = macd.macd()
                df['macd_signal'] = macd.macd_signal()
                df['macd_hist'] = macd.macd_diff()
            except Exception:
                df['macd'] = 0.0
                df['macd_signal'] = 0.0
                df['macd_hist'] = 0.0
        else:
            df['macd'] = 0.0
            df['macd_signal'] = 0.0
            df['macd_hist'] = 0.0

        # EMAs
        for span, name in [(8, 'ema_8'), (21, 'ema_21'), (50, 'ema_50')]:
            try:
                df[name] = df['close'].ewm(span=span, adjust=False).mean()
            except Exception:
                df[name] = df['close']

        # Bollinger Bands - requires 20 candles
        if len(df) >= 20:
            try:
                bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2.0)
                df['bb_upper'] = bb.bollinger_hband()
                df['bb_middle'] = bb.bollinger_mavg()
                df['bb_lower'] = bb.bollinger_lband()
                # Add EPSILON to prevent division by zero
                df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_middle'].replace(0, np.nan) + EPSILON)
            except Exception:
                df['bb_upper'] = np.nan
                df['bb_middle'] = np.nan
                df['bb_lower'] = np.nan
                df['bb_width'] = np.nan
        else:
            df['bb_upper'] = np.nan
            df['bb_middle'] = np.nan
            df['bb_lower'] = np.nan
            df['bb_width'] = np.nan

        # Volume SMA and ratio
        df['volume_sma'] = df['volume'].rolling(20).mean().ffill().fillna(1.0)
        df['volume_ratio'] = (df['volume'] / df['volume_sma']).replace([np.inf, -np.inf], 1.0).fillna(1.0)

        # VWAP
        try:
            typical = (df['high'] + df['low'] + df['close']) / 3.0
            df['vwap'] = (typical * df['volume']).cumsum() / df['volume'].cumsum().replace(0, np.nan)
        except Exception:
            df['vwap'] = df['close']

        # ROC
        df['roc_5'] = df['close'].pct_change(5).fillna(0)

        # POC (Volume Profile)
        try:
            window = min(200, len(df))
            prices = df['close'].iloc[-window:]
            volumes = df['volume'].iloc[-window:]
            counts, bin_edges, _ = binned_statistic(prices, volumes, statistic='sum', bins=40)
            max_idx = int(np.nanargmax(counts))
            poc = float((bin_edges[max_idx] + bin_edges[max_idx+1]) / 2.0)
            df['vprofile_poc'] = poc
        except Exception:
            df['vprofile_poc'] = np.nan

        # ===== TREND & VOLATILITY INDICATORS =====

        # 1. Ichimoku Cloud - requires 52 candles
        if len(df) >= 52:
            try:
                ichimoku = ta.trend.IchimokuIndicator(df['high'], df['low'], window1=9, window2=26, window3=52)
                df['ichimoku_base'] = ichimoku.ichimoku_base_line()
                df['ichimoku_conv'] = ichimoku.ichimoku_conversion_line()
                df['ichimoku_a'] = ichimoku.ichimoku_a()
                df['ichimoku_b'] = ichimoku.ichimoku_b()
            except Exception:
                df['ichimoku_base'] = np.nan
                df['ichimoku_conv'] = np.nan
                df['ichimoku_a'] = np.nan
                df['ichimoku_b'] = np.nan
        else:
            df['ichimoku_base'] = np.nan
            df['ichimoku_conv'] = np.nan
            df['ichimoku_a'] = np.nan
            df['ichimoku_b'] = np.nan

        # 2. Keltner Channels - requires 20 candles
        if len(df) >= 20:
            try:
                kc = ta.volatility.KeltnerChannel(df['high'], df['low'], df['close'], window=20, window_atr=10)
                df['kc_high'] = kc.keltner_channel_hband()
                df['kc_mid'] = kc.keltner_channel_mband()
                df['kc_low'] = kc.keltner_channel_lband()
            except Exception:
                df['kc_high'] = np.nan
                df['kc_mid'] = np.nan
                df['kc_low'] = np.nan
        else:
            df['kc_high'] = np.nan
            df['kc_mid'] = np.nan
            df['kc_low'] = np.nan

        # 3. Donchian Channels - requires 20 candles
        if len(df) >= 20:
            try:
                donchian_high = df['high'].rolling(window=20).max()
                donchian_low = df['low'].rolling(window=20).min()
                df['donchian_high'] = donchian_high
                df['donchian_low'] = donchian_low
                df['donchian_mid'] = (donchian_high + donchian_low) / 2.0
            except Exception:
                df['donchian_high'] = np.nan
                df['donchian_low'] = np.nan
                df['donchian_mid'] = np.nan
        else:
            df['donchian_high'] = np.nan
            df['donchian_low'] = np.nan
            df['donchian_mid'] = np.nan

        # 4. Parabolic SAR
        try:
            psar = ta.trend.PSARIndicator(df['high'], df['low'], df['close'], iaf=0.02, maxaf=0.2)
            df['psar'] = psar.psar()
            df['psar_ep'] = psar.psar_ep()
            df['psar_af'] = psar.psar_af()
        except Exception:
            df['psar'] = np.nan
            df['psar_ep'] = np.nan
            df['psar_af'] = np.nan

        # 5. ATR Trailing Stop
        try:
            atr = df['atr'].fillna(method='ffill').fillna(df['close'] * 0.02)
            multiplier = 3.0
            hl2 = (df['high'] + df['low']) / 2.0
            df['atr_trailing_stop'] = hl2 - (atr * multiplier)
        except Exception:
            df['atr_trailing_stop'] = np.nan

        # 6. Elder Ray Index
        try:
            ema_13 = df['close'].ewm(span=13, adjust=False).mean()
            df['elder_bull_power'] = df['high'] - ema_13
            df['elder_bear_power'] = df['low'] - ema_13
        except Exception:
            df['elder_bull_power'] = np.nan
            df['elder_bear_power'] = np.nan

        # 7. Vortex Indicator - requires 14 candles
        if len(df) >= 14:
            try:
                vi = ta.trend.VortexIndicator(df['high'], df['low'], df['close'], window=14)
                df['vortex_vi_plus'] = vi.vortex_indicator_pos()
                df['vortex_vi_minus'] = vi.vortex_indicator_neg()
            except Exception:
                df['vortex_vi_plus'] = np.nan
                df['vortex_vi_minus'] = np.nan
        else:
            df['vortex_vi_plus'] = np.nan
            df['vortex_vi_minus'] = np.nan

        # 8. Chande Momentum Oscillator (CMO) - requires 9 candles
        if len(df) >= 9:
            try:
                cmo = ta.momentum.CMOIndicator(df['close'], window=9)
                df['cmo'] = cmo.cmo()
            except Exception:
                df['cmo'] = np.nan
        else:
            df['cmo'] = np.nan

        # ===== VOLUME & MONEY FLOW INDICATORS =====

        # 9. Chaikin Money Flow (CMF) - requires 20 candles
        if len(df) >= 20:
            try:
                cmf = ta.volume.ChaikinMoneyFlowIndicator(df['high'], df['low'], df['close'], df['volume'], window=20)
                df['cmf'] = cmf.chaikin_money_flow()
            except Exception:
                df['cmf'] = 0.0
        else:
            df['cmf'] = 0.0

        # 10. On-Balance Volume (OBV)
        try:
            obv = ta.volume.OnBalanceVolumeIndicator(df['close'], df['volume'])
            df['obv'] = obv.on_balance_volume()
        except Exception:
            df['obv'] = df['volume'].cumsum()

        # 11. Money Flow Index (MFI) - requires 14 candles
        if len(df) >= 14:
            try:
                mfi = ta.volume.MFIIndicator(df['high'], df['low'], df['close'], df['volume'], window=14)
                df['mfi'] = mfi.money_flow_index()
            except Exception:
                df['mfi'] = 50.0
        else:
            df['mfi'] = 50.0

        # 12. Accumulation/Distribution Line (ADL)
        try:
            ad = ta.volume.AccDistIndexIndicator(df['high'], df['low'], df['close'], df['volume'])
            df['adl'] = ad.acc_dist_index()
        except Exception:
            df['adl'] = 0.0

        # 13. Klinger Oscillator - requires 55 candles
        if len(df) >= 55:
            try:
                ko = ta.volume.KlingerVolumeOscillator(df['high'], df['low'], df['close'], df['volume'], window1=34, window2=55, window_sign=13)
                df['klinger_oscillator'] = ko.kvo()
                df['klinger_signal'] = ko.kvo_signal()
            except Exception:
                df['klinger_oscillator'] = 0.0
                df['klinger_signal'] = 0.0
        else:
            df['klinger_oscillator'] = 0.0
            df['klinger_signal'] = 0.0

        # 14. Market Facilitation Index
        try:
            mfi_custom = df['high'] - df['low']
            mfi_custom = mfi_custom / (df['volume'].replace(0, 1) + EPSILON)
            df['mfi_custom'] = mfi_custom
        except Exception:
            df['mfi_custom'] = np.nan

        # ===== MOMENTUM INDICATORS =====

        # 15. Commodity Channel Index (CCI) - requires 20 candles
        if len(df) >= 20:
            try:
                cci = ta.trend.CCIIndicator(df['high'], df['low'], df['close'], window=20)
                df['cci'] = cci.cci()
            except Exception:
                df['cci'] = 0.0
        else:
            df['cci'] = 0.0

        # 16. Williams %R - requires 14 candles
        if len(df) >= 14:
            try:
                williams_r = ta.momentum.WilliamsRIndicator(df['high'], df['low'], df['close'], lbp=14)
                df['williams_r'] = williams_r.williams_r()
            except Exception:
                df['williams_r'] = -50.0
        else:
            df['williams_r'] = -50.0

        # 17. Stochastic RSI - requires 14 candles
        if len(df) >= 14:
            try:
                stoch_rsi = ta.momentum.StochasticOscillator(df['close'], window=14, smooth_window=3)
                df['stoch_rsi_k'] = stoch_rsi.stoch()
                df['stoch_rsi_d'] = stoch_rsi.stoch_signal()
            except Exception:
                df['stoch_rsi_k'] = 50.0
                df['stoch_rsi_d'] = 50.0
        else:
            df['stoch_rsi_k'] = 50.0
            df['stoch_rsi_d'] = 50.0

        # 18. Ultimate Oscillator (UO) - requires 28 candles
        if len(df) >= 28:
            try:
                uo = ta.momentum.UltimateOscillator(df['high'], df['low'], df['close'], window1=7, window2=14, window3=28)
                df['ultimate_oscillator'] = uo.ultimate_oscillator()
            except Exception:
                df['ultimate_oscillator'] = 50.0
        else:
            df['ultimate_oscillator'] = 50.0

        # 19. ADX - requires 14 candles
        if len(df) >= 14:
            try:
                adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14)
                df['adx'] = adx.adx()
                df['adx_pos'] = adx.adx_pos()
                df['adx_neg'] = adx.adx_neg()
            except Exception:
                df['adx'] = 20.0
                df['adx_pos'] = 20.0
                df['adx_neg'] = 20.0
        else:
            df['adx'] = 20.0
            df['adx_pos'] = 20.0
            df['adx_neg'] = 20.0

        # 20. Awesome Oscillator
        try:
            median_price = (df['high'] + df['low']) / 2
            df['awesome_oscillator'] = median_price.rolling(5).mean() - median_price.rolling(34).mean()
        except Exception:
            df['awesome_oscillator'] = 0.0

        # ===== ADVANCED VOLUME =====

        # 21. Volume Profile (VAH/VAL)
        try:
            window = min(200, len(df))
            prices = df['close'].iloc[-window:]
            volumes = df['volume'].iloc[-window:]
            
            # Value Area High/Low (68% of volume)
            cumsum_vol = volumes.cumsum()
            total_vol = cumsum_vol.iloc[-1]
            threshold = total_vol * 0.68
            
            sorted_idx = np.argsort(volumes.values)[::-1]
            top_68_idx = sorted_idx[:max(1, len(sorted_idx) // 3)]
            top_prices = prices.iloc[top_68_idx]
            
            df['vprofile_val_high'] = top_prices.max()
            df['vprofile_val_low'] = top_prices.min()
        except Exception:
            df['vprofile_val_high'] = np.nan
            df['vprofile_val_low'] = np.nan

        # ===== ADDITIONAL MOMENTUM =====

        # 22. Rate of Change (ROC) - 10 & 20 period
        try:
            df['roc_10'] = df['close'].pct_change(10).fillna(0)
            df['roc_20'] = df['close'].pct_change(20).fillna(0)
        except Exception:
            df['roc_10'] = 0.0
            df['roc_20'] = 0.0

        # 23. True Strength Index (TSI) - requires 25 candles
        if len(df) >= 25:
            try:
                tsi = ta.momentum.TSIIndicator(df['close'], window_fast=25, window_slow=13)
                df['tsi'] = tsi.tsi()
            except Exception:
                df['tsi'] = 0.0
        else:
            df['tsi'] = 0.0

        # 24. Know Sure Thing (KST) - requires 30 candles
        if len(df) >= 30:
            try:
                kst = ta.momentum.KSTIndicator(df['close'], roc1=10, roc2=15, roc3=20, roc4=30,
                                                window1=10, window2=10, window3=10, window4=15)
                df['kst'] = kst.kst()
                df['kst_signal'] = kst.kst_sig()
            except Exception:
                df['kst'] = 0.0
                df['kst_signal'] = 0.0
        else:
            df['kst'] = 0.0
            df['kst_signal'] = 0.0

        # ===== NEW INDICATORS ADDED =====

        # 25. Ease of Movement (EOM)
        try:
            distance = ((df['high'] + df['low']) / 2) - ((df['high'].shift(1) + df['low'].shift(1)) / 2)
            box_ratio = (df['volume'] / 1000000) / (df['high'] - df['low'] + EPSILON)
            df['eom'] = distance / (box_ratio + EPSILON)
            df['eom'] = df['eom'].rolling(14).mean()
        except Exception:
            df['eom'] = 0.0

        # 26. Volume Price Trend (VPT)
        try:
            vpt = ((df['close'] - df['close'].shift(1)) / df['close'].shift(1)) * df['volume']
            df['vpt'] = vpt.cumsum()
        except Exception:
            df['vpt'] = 0.0

        # 27. Negative Volume Index (NVI)
        try:
            nvi = [1000]
            for i in range(1, len(df)):
                if df['volume'].iloc[i] < df['volume'].iloc[i-1]:
                    nvi.append(nvi[-1] + ((df['close'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]) * nvi[-1])
                else:
                    nvi.append(nvi[-1])
            df['nvi'] = nvi
        except Exception:
            df['nvi'] = 1000.0

        # 28. Positive Volume Index (PVI)
        try:
            pvi = [1000]
            for i in range(1, len(df)):
                if df['volume'].iloc[i] > df['volume'].iloc[i-1]:
                    pvi.append(pvi[-1] + ((df['close'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]) * pvi[-1])
                else:
                    pvi.append(pvi[-1])
            df['pvi'] = pvi
        except Exception:
            df['pvi'] = 1000.0

        # 29. Volume Oscillator
        try:
            volume_fast = df['volume'].rolling(5).mean()
            volume_slow = df['volume'].rolling(20).mean()
            df['volume_oscillator'] = ((volume_fast - volume_slow) / (volume_slow + EPSILON)) * 100
        except Exception:
            df['volume_oscillator'] = 0.0

        # 30. Chaikin Oscillator
        try:
            adl = df['adl'] if 'adl' in df else 0
            df['chaikin_osc'] = adl.rolling(3).mean() - adl.rolling(10).mean()
        except Exception:
            df['chaikin_osc'] = 0.0

        # 31. Coppock Curve
        try:
            roc_14 = df['close'].pct_change(14) * 100
            roc_11 = df['close'].pct_change(11) * 100
            wma = (roc_14 + roc_11).rolling(10).mean()
            df['coppock'] = wma
        except Exception:
            df['coppock'] = 0.0

        # 32. TRIX
        try:
            triple_ema = df['close'].ewm(span=15).mean().ewm(span=15).mean().ewm(span=15).mean()
            df['trix'] = triple_ema.pct_change() * 100
        except Exception:
            df['trix'] = 0.0

        # 33. Mass Index
        try:
            high_low_range = df['high'] - df['low']
            ema9 = high_low_range.ewm(span=9).mean()
            ema9_ema9 = ema9.ewm(span=9).mean()
            mass_index = (ema9 / (ema9_ema9 + EPSILON)).rolling(25).sum()
            df['mass_index'] = mass_index
        except Exception:
            df['mass_index'] = 0.0

        # 34. Vertical Horizontal Filter (VHF)
        try:
            period = 28
            close = df['close']
            hcp = close.rolling(period).max()
            lcp = close.rolling(period).min()
            numerator = hcp - lcp
            denominator = (close - close.shift(1)).abs().rolling(period).sum()
            df['vhf'] = numerator / (denominator + EPSILON)
        except Exception:
            df['vhf'] = 0.0

        # 35. Relative Vigor Index (RVI)
        try:
            close_open = df['close'] - df['open']
            high_low = df['high'] - df['low']
            numerator = close_open.rolling(10).mean()
            denominator = high_low.rolling(10).mean()
            df['rvi'] = numerator / (denominator + EPSILON)
            df['rvi_signal'] = df['rvi'].rolling(4).mean()
        except Exception:
            df['rvi'] = 0.0
            df['rvi_signal'] = 0.0

        # ==================== FILL NaNs SAFELY ====================
        df = df.ffill().bfill().fillna(0)
        return df

    def calculate_volatility_stops(self, df: pd.DataFrame, entry_price: float, action: str, atr_multiplier: float = None, use_pivot_levels: bool = True):
        """Calculate volatility-based stops using new indicators (Keltner, Donchian)"""
        if df is None or df.empty:
            return {'stop_loss': None, 'take_profit': None, 'risk_reward': 0}
        
        atr = float(df['atr'].iloc[-1]) if 'atr' in df and df['atr'].iloc[-1] > 0 else entry_price * 0.02
        if atr_multiplier is None:
            atr_multiplier = Config.ATR_STOP_MULTIPLIER
        tp_multiplier = Config.ATR_TP_MULTIPLIER
        
        # Try Keltner Channel first
        if 'kc_high' in df and 'kc_low' in df and pd.notna(df['kc_high'].iloc[-1]):
            if action == 'BUY':
                stop_loss = float(df['kc_low'].iloc[-1]) * 0.995
                take_profit = entry_price + atr * tp_multiplier
            else:
                stop_loss = float(df['kc_high'].iloc[-1]) * 1.005
                take_profit = entry_price - atr * tp_multiplier
        else:
            # Fallback to ATR
            if action == 'BUY':
                stop_loss = entry_price - atr * atr_multiplier
                take_profit = entry_price + atr * tp_multiplier
            elif action == 'SELL':
                stop_loss = entry_price + atr * atr_multiplier
                take_profit = entry_price - atr * tp_multiplier
            else:
                return {'stop_loss': None, 'take_profit': None, 'risk_reward': 0}
        
        # ensure stop is on the other side
        if action == 'BUY' and stop_loss >= entry_price:
            stop_loss = entry_price * 0.99
        if action == 'SELL' and stop_loss <= entry_price:
            stop_loss = entry_price * 1.01
        
        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)
        rr = reward / risk if risk > 0 else 0
        
        return {
            'stop_loss': round(stop_loss, 6),
            'take_profit': round(take_profit, 6),
            'atr': round(atr, 6),
            'atr_percent': round(atr / entry_price, 4),
            'risk_reward': round(rr, 2)
        }

    def find_support_resistance(self, df: pd.DataFrame) -> Tuple[List[float], List[float]]:
        """Find S/R using Donchian channels and swing points"""
        try:
            if df is None or df.empty or len(df) < 20:
                return [], []
            
            supports = []
            resistances = []
            
            # Use Donchian lows as supports, highs as resistance
            if 'donchian_low' in df:
                supports.append(float(df['donchian_low'].iloc[-1]))
            if 'donchian_high' in df:
                resistances.append(float(df['donchian_high'].iloc[-1]))
            
            return supports, resistances
        except Exception:
            return [], []