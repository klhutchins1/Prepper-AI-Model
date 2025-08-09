"""
Exit management and resource cleanup for the document processing system.
"""

import logging
import signal
import threading
import atexit
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

logger = logging.getLogger(__name__)


class GracefulExit(Exception):
    """Exception raised when graceful exit is requested."""
    pass


class ExitManager:
    """Manages graceful program exit and resource cleanup."""
    
    def __init__(self):
        self.exit_requested = threading.Event()
        self.executors = []
        self.progress_bars = []
        self.cleanup_handlers = []
        
        # Register signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        # Register cleanup on normal exit
        atexit.register(self.cleanup)
    
    def _signal_handler(self, signum, frame):
        """Handle exit signals."""
        logger.info(f"Received exit signal {signum}, initiating graceful shutdown...")
        self.request_exit()
    
    def request_exit(self):
        """Request graceful exit."""
        self.exit_requested.set()
        logger.info("Exit requested - finishing current operations...")
    
    def is_exit_requested(self) -> bool:
        """Check if exit has been requested."""
        return self.exit_requested.is_set()
    
    def register_executor(self, executor: ThreadPoolExecutor):
        """Register an executor for cleanup."""
        self.executors.append(executor)
    
    def register_progress_bar(self, pbar: tqdm):
        """Register a progress bar for cleanup."""
        self.progress_bars.append(pbar)
    
    def register_cleanup_handler(self, handler):
        """Register a cleanup handler."""
        self.cleanup_handlers.append(handler)
    
    def cleanup(self):
        """Perform cleanup operations."""
        logger.info("Performing cleanup...")
        
        # Close progress bars
        for pbar in self.progress_bars:
            try:
                pbar.close()
            except Exception as e:
                logger.debug(f"Error closing progress bar: {e}")
        
        # Shutdown executors
        for executor in self.executors:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.debug(f"Error shutting down executor: {e}")
        
        # Run custom cleanup handlers
        for handler in self.cleanup_handlers:
            try:
                handler()
            except Exception as e:
                logger.debug(f"Error in cleanup handler: {e}")
        
        logger.info("Cleanup completed")


# Global exit manager instance
exit_manager = ExitManager()
