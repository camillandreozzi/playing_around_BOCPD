"""Localization of synthetic soft red–green watermark evidence."""

from .bayes import BayesianConfig, DetectionResult, OnlineDetector, detect_offline, detect_online
from .simulation import SimulationConfig, simulate, randomized_pvalues
from .wiser import WiserConfig, detect_wiser
from .aligator import AolConfig, aligator_scores, detect_aol

__all__ = [
    "BayesianConfig", "DetectionResult", "OnlineDetector", "detect_offline",
    "detect_online", "SimulationConfig", "simulate", "randomized_pvalues",
    "WiserConfig", "detect_wiser", "AolConfig", "detect_aol", "aligator_scores",
]
