# correlation_analyzer.py - Enhanced Correlation Analysis with BTC Dominance
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import logging
from scipy import stats

class CorrelationAnalyzer:
    """
    Advanced correlation analysis including BTC dominance and sector rotation
    """
    
    def __init__(self):
        self.correlation_history = []
        
        # Define sectors (you can expand these)
        self.sectors = {
            'L1': ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'AVAX/USDT', 'ADA/USDT'],
            'L2': ['MATIC/USDT', 'ARB/USDT', 'OP/USDT'],
            'DeFi': ['UNI/USDT', 'AAVE/USDT', 'MKR/USDT', 'COMP/USDT'],
            'Meme': ['DOGE/USDT', 'SHIB/USDT', 'PEPE/USDT'],
            'AI': ['FET/USDT', 'AGIX/USDT', 'OCEAN/USDT'],
            'Gaming': ['AXS/USDT', 'SAND/USDT', 'MANA/USDT']
        }
    
    def analyze_btc_dominance(self, btc_price: pd.Series, total_market_cap: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Analyze BTC dominance and its impact on altcoins
        
        Args:
            btc_price: BTC price series
            total_market_cap: Total crypto market cap (if available)
        
        Returns:
            Dict with dominance analysis
        """
        try:
            result = {
                'btc_dominance_trend': 'NEUTRAL',
                'altcoin_season': False,
                'dominance_score': 0.5,
                'reasons': []
            }
            
            if len(btc_price) < 20:
                return result
            
            # Calculate BTC dominance (simplified - using price as proxy)
            # In real implementation, you'd use actual market cap data
            btc_trend = (btc_price.iloc[-1] / btc_price.iloc[-20] - 1) * 100
            
            # Determine if it's altcoin season (BTC dominance decreasing)
            if btc_trend < -5:
                result['btc_dominance_trend'] = 'DECREASING'
                result['altcoin_season'] = True
                result['dominance_score'] = 0.8
                result['reasons'].append(f"BTC dominance decreasing ({btc_trend:.1f}%) - Altcoin season likely")
            elif btc_trend > 5:
                result['btc_dominance_trend'] = 'INCREASING'
                result['altcoin_season'] = False
                result['dominance_score'] = 0.3
                result['reasons'].append(f"BTC dominance increasing ({btc_trend:.1f}%) - BTC strength")
            else:
                result['btc_dominance_trend'] = 'NEUTRAL'
                result['dominance_score'] = 0.5
                result['reasons'].append("BTC dominance stable")
            
            return result
            
        except Exception as e:
            logging.error(f"Error in analyze_btc_dominance: {e}")
            return {'btc_dominance_trend': 'NEUTRAL', 'altcoin_season': False, 'dominance_score': 0.5, 'reasons': []}
    
    def analyze_sector_rotation(self, price_data: Dict[str, pd.Series]) -> Dict[str, Any]:
        """
        Analyze which sectors are currently strong/weak
        
        Args:
            price_data: Dict of symbol -> price series
        
        Returns:
            Dict with sector performance analysis
        """
        try:
            result = {
                'strongest_sector': 'UNKNOWN',
                'weakest_sector': 'UNKNOWN',
                'sector_performance': {},
                'rotation_score': 0.5,
                'reasons': []
            }
            
            if len(price_data) < 3:
                return result
            
            # Calculate 24h performance for each symbol
            symbol_perf = {}
            for symbol, prices in price_data.items():
                if len(prices) >= 2:
                    perf = (prices.iloc[-1] / prices.iloc[-2] - 1) * 100
                    symbol_perf[symbol] = perf
            
            # Calculate sector averages
            sector_perf = {}
            for sector, symbols in self.sectors.items():
                performances = [symbol_perf[s] for s in symbols if s in symbol_perf]
                if performances:
                    sector_perf[sector] = np.mean(performances)
            
            if not sector_perf:
                return result
            
            # Find strongest and weakest sectors
            strongest = max(sector_perf.items(), key=lambda x: x[1])
            weakest = min(sector_perf.items(), key=lambda x: x[1])
            
            result['strongest_sector'] = strongest[0]
            result['weakest_sector'] = weakest[0]
            result['sector_performance'] = sector_perf
            result['rotation_score'] = 0.5 + (strongest[1] - weakest[1]) / 100
            
            # Add reasons
            result['reasons'].append(f"Strongest sector: {strongest[0]} ({strongest[1]:.1f}%)")
            result['reasons'].append(f"Weakest sector: {weakest[0]} ({weakest[1]:.1f}%)")
            
            if strongest[1] > 5 and weakest[1] < -5:
                result['reasons'].append("Strong sector rotation detected")
            
            return result
            
        except Exception as e:
            logging.error(f"Error in analyze_sector_rotation: {e}")
            return result
    
    def analyze_correlation_with_btc(self, symbol: str, btc_prices: pd.Series, 
                                      symbol_prices: pd.Series, window: int = 50) -> Dict[str, Any]:
        """
        Analyze correlation between a symbol and BTC
        
        Returns:
            Dict with correlation analysis
        """
        try:
            result = {
                'correlation': 0.0,
                'correlation_strength': 'NEUTRAL',
                'beta': 1.0,
                'reasons': []
            }
            
            if len(btc_prices) < window or len(symbol_prices) < window:
                return result
            
            # Align series
            common_idx = btc_prices.index.intersection(symbol_prices.index)
            if len(common_idx) < window:
                return result
            
            btc_aligned = btc_prices.loc[common_idx].iloc[-window:]
            sym_aligned = symbol_prices.loc[common_idx].iloc[-window:]
            
            # Calculate returns
            btc_returns = btc_aligned.pct_change().dropna()
            sym_returns = sym_aligned.pct_change().dropna()
            
            if len(btc_returns) < 10 or len(sym_returns) < 10:
                return result
            
            # Calculate correlation
            correlation = btc_returns.corr(sym_returns)
            
            # Calculate beta (simplified)
            covariance = btc_returns.cov(sym_returns)
            variance = btc_returns.var()
            beta = covariance / variance if variance > 0 else 1.0
            
            result['correlation'] = round(correlation, 3)
            result['beta'] = round(beta, 3)
            
            # Determine strength
            if abs(correlation) > 0.7:
                result['correlation_strength'] = 'STRONG'
            elif abs(correlation) > 0.4:
                result['correlation_strength'] = 'MODERATE'
            else:
                result['correlation_strength'] = 'WEAK'
            
            result['reasons'].append(f"BTC correlation: {correlation:.2f} ({result['correlation_strength']})")
            result['reasons'].append(f"Beta to BTC: {beta:.2f}")
            
            return result
            
        except Exception as e:
            logging.error(f"Error in analyze_correlation_with_btc: {e}")
            return result
    
    def generate_correlation_signal(self, symbol: str, btc_correlation: Dict[str, Any],
                                    btc_dominance: Dict[str, Any], 
                                    sector_rotation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate final correlation-based signal
        
        Returns:
            Dict with score and direction
        """
        try:
            score = 0.5
            direction = 'NEUTRAL'
            reasons = []
            
            # Factor 1: BTC correlation alignment
            if btc_correlation.get('correlation', 0) > 0.7:
                # High correlation with BTC
                if btc_dominance.get('btc_dominance_trend') == 'INCREASING':
                    score += 0.1
                    reasons.append("High BTC correlation with increasing dominance")
                elif btc_dominance.get('btc_dominance_trend') == 'DECREASING':
                    score -= 0.1
                    reasons.append("High BTC correlation but dominance decreasing")
            
            # Factor 2: Altcoin season
            if btc_dominance.get('altcoin_season', False):
                # Altcoin season - good for longs on alts
                score += 0.15
                reasons.append("Altcoin season detected")
            
            # Factor 3: Sector strength
            strongest_sector = sector_rotation.get('strongest_sector', 'UNKNOWN')
            if strongest_sector != 'UNKNOWN':
                # Check if our symbol belongs to strong sector
                for sector, symbols in self.sectors.items():
                    if symbol in symbols:
                        if sector == strongest_sector:
                            score += 0.2
                            reasons.append(f"Symbol in strongest sector: {sector}")
                        elif sector == sector_rotation.get('weakest_sector'):
                            score -= 0.15
                            reasons.append(f"Symbol in weakest sector: {sector}")
                        break
            
            return {
                'score': min(0.99, max(0.01, score)),
                'direction': direction,
                'reasons': reasons
            }
            
        except Exception as e:
            logging.error(f"Error in generate_correlation_signal: {e}")
            return {'score': 0.5, 'direction': 'NEUTRAL', 'reasons': []}