import logging
import logging.handlers
from pathlib import Path
from typing import Optional, Dict, Any

class LoggingConfig:
    """Centralized logging configuration."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._loggers = {}
    
    def setup_logging(self, 
                     component: str,
                     log_level: str = "INFO",
                     log_file: Optional[str] = None,
                     log_format: Optional[str] = None) -> logging.Logger:
        """Setup logging for a component.
        
        Args:
            component: Component name (e.g., 'rag_system', 'inference_engine')
            log_level: Logging level
            log_file: Log file path (optional)
            log_format: Log format string (optional)
            
        Returns:
            Configured logger instance
        """
        if component in self._loggers:
            return self._loggers[component]
        
        # Create logger
        logger = logging.getLogger(component)
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # Create formatter
        if log_format is None:
            log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        formatter = logging.Formatter(log_format)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler (if specified)
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Use rotating file handler for large log files
            file_handler = logging.handlers.RotatingFileHandler(
                log_path,
                maxBytes=10*1024*1024,  # 10MB
                backupCount=5
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        self._loggers[component] = logger
        return logger
    
    def get_logger(self, component: str) -> logging.Logger:
        """Get existing logger for component."""
        if component not in self._loggers:
            return self.setup_logging(component)
        return self._loggers[component]
    
    def setup_component_logging(self, component: str, config: Dict[str, Any]) -> logging.Logger:
        """Setup logging for a component using configuration."""
        log_config = config.get('logging', {})
        
        return self.setup_logging(
            component=component,
            log_level=log_config.get('level', 'INFO'),
            log_file=log_config.get('log_file'),
            log_format=log_config.get('format')
        )
    
    def set_level(self, component: str, level: str):
        """Set log level for a component."""
        if component in self._loggers:
            self._loggers[component].setLevel(getattr(logging, level.upper()))
    
    def get_all_loggers(self) -> Dict[str, logging.Logger]:
        """Get all configured loggers."""
        return self._loggers.copy()
