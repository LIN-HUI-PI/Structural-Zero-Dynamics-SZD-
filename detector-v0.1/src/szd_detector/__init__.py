"""Public API for SZD Detector v0.1."""

from .core import DetectorConfig, DetectionResult, detect

__all__ = ["DetectorConfig", "DetectionResult", "detect"]
__version__ = "0.1.0"

