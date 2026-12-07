"""Localization of synthetic soft red–green watermark evidence."""

from .bayes import BayesianConfig, DetectionResult, OnlineDetector, detect_offline, detect_online
from .simulation import SimulationConfig, simulate, randomized_pvalues
from .spot import SpotConfig, detect_spot

__all__ = [
    "BayesianConfig", "DetectionResult", "OnlineDetector", "detect_offline",
    "detect_online", "SimulationConfig", "simulate", "randomized_pvalues",
    "SpotConfig", "detect_spot",
]
