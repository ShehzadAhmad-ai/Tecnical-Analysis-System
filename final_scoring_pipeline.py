# final_scoring_pipeline.py
"""
Final Scoring Pipeline (Phase 8)
Combines all phase scores into final probability using weighted ensemble
Features:
- Configurable weights from config.py
- Bayesian adjustment based on historical performance
- Confidence calibration
- Grade assignment (A, B, C, D, F)
- Edge persistence tracking
"""
from typing import Dict, Optional, List, Any, Tuple
import numpy as np
from datetime import datetime

from config import Config
from logger import log
from signal_model import Signal, SignalStatus
EPSILON = 1e-10  # Small value to prevent division by zero

class FinalScoringPipeline:
    """
    Final Scoring Pipeline
    - Takes signal with all phase scores (0-7)
    - Calculates final probability using weighted ensemble
    - Applies Bayesian adjustment if historical data available
    - Assigns grade and confidence
    """
    
    def __init__(self):
        # Load weights from config (must sum to 1.0)
        self.weights = self._initialize_weights()
        
        # Historical performance tracking for Bayesian adjustment
        self.performance_history = []
        self.max_history = 100
        
        # Grade thresholds
        self.grade_thresholds = {
            'A': 0.85,
            'B+': 0.78,
            'B': 0.72,
            'B-': 0.65,
            'C+': 0.60,
            'C': 0.55,
            'C-': 0.50,
            'D': 0.0
        }
        
        log.info("Final Scoring Pipeline initialized")
        log.info(f"  Technical weight: {self.weights['technical']:.2f}")
        log.info(f"  MTF weight: {self.weights['mtf']:.2f}")
        log.info(f"  Smart Money weight: {self.weights['smart_money']:.2f}")
        log.info(f"  Light Confirm weight: {self.weights['light_confirm']:.2f}")
        log.info(f"  Risk weight: {self.weights['risk']:.2f}")
        log.info(f"  Timing weight: {self.weights['timing']:.2f}")
    
    def _initialize_weights(self) -> Dict[str, float]:
        """Initialize weights from config or defaults"""
        # Default weights (sum to 1.0)
        default_weights = {
            'technical': 0.25,
            'mtf': 0.20,
            'smart_money': 0.20,
            'light_confirm': 0.15,
            'risk': 0.10,
            'timing': 0.10
        }
        
        # Try to load from config if available
        weights = {}
        weights['technical'] = getattr(Config, 'FINAL_WEIGHT_TECHNICAL', default_weights['technical'])
        weights['mtf'] = getattr(Config, 'FINAL_WEIGHT_MTF', default_weights['mtf'])
        weights['smart_money'] = getattr(Config, 'FINAL_WEIGHT_SMART_MONEY', default_weights['smart_money'])
        weights['light_confirm'] = getattr(Config, 'FINAL_WEIGHT_LIGHT_CONFIRM', default_weights['light_confirm'])
        weights['risk'] = getattr(Config, 'FINAL_WEIGHT_RISK', default_weights['risk'])
        weights['timing'] = getattr(Config, 'FINAL_WEIGHT_TIMING', default_weights['timing'])
        
        # Normalize to ensure sum = 1.0
        total = sum(weights.values())
        if abs(total - 1.0) > 0.01:  # If not close to 1.0
            log.warning(f"Weights sum to {total:.2f}, normalizing to 1.0")
            for key in weights:
                weights[key] /= total
        
        return weights
    
    def process_signal(self, signal: Signal) -> Optional[Signal]:
        """
        Process a signal through final scoring
        
        Args:
            signal: Signal that passed Phase 7 (Timing)
        
        Returns:
            Updated signal with final probability and grade
        """
        # Only run on signals that passed Timing
        if signal.status not in [SignalStatus.TIMING_PASSED, SignalStatus.RISK_PASSED]:
         log.debug(f"Signal status {signal.status} not eligible for final scoring")
         return None

        try:
            # ===== 1. COLLECT ALL SCORES =====
            scores = self._collect_scores(signal)
            
            # ===== 2. CALCULATE WEIGHTED ENSEMBLE =====
            base_probability = self._calculate_weighted_score(scores)
            
            # ===== 3. APPLY BAYESIAN ADJUSTMENT =====
            adjusted_probability = self._bayesian_adjustment(base_probability, signal)
            
            # ===== 4. CALIBRATE CONFIDENCE =====
            calibrated_prob, confidence = self._calibrate_confidence(
                adjusted_probability, scores, signal
            )
            
            # ===== 5. ASSIGN GRADE =====
            grade = self._assign_grade(calibrated_prob)
            
            # ===== 6. CALCULATE EDGE PERSISTENCE =====
            edge_persistence = self._calculate_edge_persistence(calibrated_prob)
            
            # ===== 7. UPDATE SIGNAL =====
            signal.probability = calibrated_prob
            signal.confidence_level = confidence
            signal.final_score = calibrated_prob  # Alias for compatibility
            signal.signal_grade = grade
            signal.edge_persistence = edge_persistence
            
            # Add scoring reasons
            signal.confirmation_reasons.extend([
                f"Final probability: {calibrated_prob:.1%}",
                f"Grade: {grade}",
                f"Confidence: {confidence:.1%}"
            ])
            
            signal.status = SignalStatus.FINAL
            
            # Terminal output
            self._print_final_output(signal, scores, calibrated_prob, grade, confidence)
            
            return signal
            
        except Exception as e:
            log.error(f"Error in final scoring for {signal.symbol}: {e}")
            return signal  # Return original on error
    
    def _collect_scores(self, signal: Signal) -> Dict[str, float]:
        """Collect all scores from signal"""
        scores = {}
        
        # Phase 2 - Technical
        scores['technical'] = signal.technical_score
        
        # Phase 3 - MTF
        scores['mtf'] = signal.mtf_score
        
        # Phase 4 - Smart Money
        scores['smart_money'] = signal.smart_money_score
        
        # Phase 5 - Light Confirmations (average of available)
        light_scores = []
        if signal.cross_asset_score > 0:
            light_scores.append(signal.cross_asset_score)
        if signal.funding_oi_score > 0:
            light_scores.append(signal.funding_oi_score)
        if signal.sentiment_score > 0:
            light_scores.append(signal.sentiment_score)
        
        scores['light_confirm'] = np.mean(light_scores) if light_scores else 0.5
        
        # Phase 6 - Risk (convert RR to score)
        # RR of 1.5 = 0.5, RR of 3.0 = 1.0
        rr = signal.risk_reward_ratio
        if rr >= 1.5:
            risk_score = min(1.0, 0.5 + (rr - 1.5) / 3.0)
        else:
            risk_score = max(0.1, rr / 3.0)
        scores['risk'] = risk_score
        
        # Phase 7 - Timing (convert minutes to confidence)
        # Shorter entry time = higher confidence
        minutes = signal.expected_minutes_to_entry
        if minutes <= 15:
            timing_score = 0.9
        elif minutes <= 30:
            timing_score = 0.7
        elif minutes <= 60:
            timing_score = 0.5
        elif minutes <= 120:
            timing_score = 0.3
        else:
            timing_score = 0.1
        scores['timing'] = timing_score
        
        return scores
    
    def _calculate_weighted_score(self, scores: Dict[str, float]) -> float:
        """Calculate weighted ensemble score"""
        total = 0.0
        for key, weight in self.weights.items():
            if key in scores:
                total += scores[key] * weight
            else:
                log.warning(f"Missing score for {key}, using 0.5")
                total += 0.5 * weight
        
        return max(0.01, min(0.99, total))
    
    def _bayesian_adjustment(self, base_prob: float, signal: Signal) -> float:
        """
        Apply Bayesian adjustment based on historical performance
        P(win|signal) = P(signal|win) * P(win) / P(signal)
        """
        if len(self.performance_history) < 10:
            return base_prob  # Not enough data
        
        # Calculate prior (overall win rate)
        wins = sum(1 for p in self.performance_history if p['won'])
        total = len(self.performance_history)
        prior = wins / total if total > 0 else 0.5
        
        # Calculate likelihood based on similar signals
        similar_signals = [
            p for p in self.performance_history 
            if abs(p['probability'] - base_prob) < 0.1
        ]
        
        if len(similar_signals) < 5:
            likelihood = prior
        else:
            similar_wins = sum(1 for p in similar_signals if p['won'])
            likelihood = similar_wins / len(similar_signals)
        
        # Bayes theorem
        evidence = (likelihood * prior) + ((1 - likelihood) * (1 - prior)) + EPSILON
        posterior = (likelihood * prior) / evidence
        
        # Blend with base probability (70% base, 30% Bayesian)
        adjusted = 0.7 * base_prob + 0.3 * posterior
        
        return max(0.01, min(0.99, adjusted))
    
    def _calibrate_confidence(self, probability: float, scores: Dict, 
                             signal: Signal) -> Tuple[float, float]:
        """
        Calibrate probability and calculate confidence level
        
        Returns:
            (calibrated_probability, confidence)
        """
        # Base confidence from score agreement
        score_values = list(scores.values())
        score_std = np.std(score_values) if len(score_values) > 1 else 0
        
        # Low variance = high agreement = high confidence
        agreement = 1.0 - min(0.5, score_std)
        
        # Adjust based on signal quality
        quality_boost = 0.0
        if signal.technical_score > 0.8:
            quality_boost += 0.05
        if signal.mtf_score > 0.8:
            quality_boost += 0.05
        if signal.smart_money_score > 0.7:
            quality_boost += 0.05
        
        # Volatility penalty
        volatility_penalty = 0.0
        if signal.volatility_state in ['HIGH', 'EXTREME']:
            volatility_penalty = 0.1
        elif signal.volatility_state == 'LOW':
            volatility_penalty = -0.05  # Bonus for low volatility
        
        # Calculate final confidence
        confidence = 0.5 + (agreement * 0.3) + quality_boost - volatility_penalty
        confidence = max(0.1, min(0.95, confidence))
        
        # Calibrate probability (shrink towards 0.5 based on confidence)
        calibration = 1.0 - (1.0 - confidence) * 0.5
        calibrated = 0.5 + (probability - 0.5) * calibration
        
        return max(0.01, min(0.99, calibrated)), confidence
    
    def _assign_grade(self, probability: float) -> str:
        """Assign letter grade based on probability"""
        for grade, threshold in self.grade_thresholds.items():
            if probability >= threshold:
                return grade
        return 'D'
    
    def _calculate_edge_persistence(self, current_prob: float) -> float:
        """
        Calculate edge persistence based on recent performance
        Returns 0-1 score
        """
        if len(self.performance_history) < 10:
            return 0.5
        
        recent = self.performance_history[-20:]
        recent_probs = [p['probability'] for p in recent]
        
        # Consistency (low variance = high persistence)
        variance = np.var(recent_probs)
        consistency = 1.0 - min(1.0, variance * 2)
        
        # Trend (increasing edge is good)
        if len(recent_probs) >= 10:
            recent_avg = np.mean(recent_probs[-5:])
            older_avg = np.mean(recent_probs[-10:-5])
            trend = (recent_avg - older_avg) * 2
            consistency += max(0, trend) * 0.3
        
        return max(0.1, min(1.0, consistency))
    
    def record_outcome(self, signal: Signal, won: bool):
        """
        Record trade outcome for Bayesian learning
        Call this when trade completes
        """
        self.performance_history.append({
            'symbol': signal.symbol,
            'probability': signal.probability,
            'grade': signal.signal_grade,
            'won': won,
            'timestamp': datetime.now()
        })
        
        # Keep only recent history
        if len(self.performance_history) > self.max_history:
            self.performance_history = self.performance_history[-self.max_history:]
    
    def _print_final_output(self, signal: Signal, scores: Dict, 
                           probability: float, grade: str, confidence: float):
        """Print formatted final output"""
        log.info("\n" + "="*60)
        log.info(f"[FINAL SCORE] {signal.symbol} {signal.timeframe}")
        log.info("="*60)
        
        # Component scores
        log.info("Component Scores:")
        log.info(f"  Technical:     {scores['technical']:.3f}")
        log.info(f"  MTF:           {scores['mtf']:.3f}")
        log.info(f"  Smart Money:   {scores['smart_money']:.3f}")
        log.info(f"  Light Confirm: {scores['light_confirm']:.3f}")
        log.info(f"  Risk:          {scores['risk']:.3f}")
        log.info(f"  Timing:        {scores['timing']:.3f}")
        
        log.info("-" * 60)
        log.info(f"Final Probability: {probability:.1%}")
        log.info(f"Grade: {grade}")
        log.info(f"Confidence: {confidence:.1%}")
        log.info(f"Edge Persistence: {signal.edge_persistence:.1%}")
        log.info("="*60)