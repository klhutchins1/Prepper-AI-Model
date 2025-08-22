from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path

class BasePipeline(ABC):
    """Abstract base class for all pipelines."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.initialized = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the pipeline."""
        pass
    
    @abstractmethod
    def process(self, input_data: Any) -> Any:
        """Process input data."""
        pass
    
    @abstractmethod
    def validate(self) -> bool:
        """Validate pipeline configuration and state."""
        pass
    
    def cleanup(self):
        """Clean up resources."""
        self.initialized = False
    
    def is_ready(self) -> bool:
        """Check if pipeline is ready for processing."""
        return self.initialized and self.validate()
    
    def get_status(self) -> Dict[str, Any]:
        """Get pipeline status."""
        return {
            'initialized': self.initialized,
            'ready': self.is_ready(),
            'config_keys': list(self.config.keys()) if self.config else []
        }
