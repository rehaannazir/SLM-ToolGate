"""SLM-ToolGate application services and ToolGuard helpers.

This package is a read-only presentation and orchestration layer around the
frozen Phase 1-4 research artifacts. It never retrains models, refits
calibrators, changes thresholds, or modifies frozen datasets/splits.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

__version__ = "3.0.0"
__all__ = ["__version__"]
