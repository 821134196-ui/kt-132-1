import os
import sys

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from config import AppConfig, load_config
from pipeline import OCRFormPipeline

__version__ = "0.1.0"
__all__ = ["AppConfig", "load_config", "OCRFormPipeline"]
