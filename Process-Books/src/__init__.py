"""
Prepper-AI-Model Document Processing Package
"""

from .document_processor import DocumentProcessor
from .exit_manager import exit_manager, GracefulExit
from .config_manager import ConfigManager

__version__ = "1.0.0"
__author__ = "Prepper-AI-Model Team"

__all__ = [
    'DocumentProcessor',
    'exit_manager',
    'GracefulExit',
    'ConfigManager'
]

