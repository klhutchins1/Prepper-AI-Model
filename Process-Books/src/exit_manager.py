"""
Exit management and resource cleanup for the document processing system.
"""

import logging
import signal
import threading
import atexit
import subprocess
import psutil
import time
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

logger = logging.getLogger(__name__)


class GracefulExit(Exception):
    """Exception raised when graceful exit is requested."""


class ExitManager:
    """Manages graceful program exit and resource cleanup."""
    
    def __init__(self):
        self.exit_requested = threading.Event()
        self.executors = []
        self.progress_bars = []
        self.cleanup_handlers = []
        self.subprocesses = []  # Track subprocesses for cleanup
        self.shutdown_timeout = 30  # Seconds to wait for graceful shutdown
        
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
    
    def register_subprocess(self, process: subprocess.Popen):
        """Register a subprocess for cleanup."""
        self.subprocesses.append(process)
    
    def unregister_subprocess(self, process: subprocess.Popen):
        """Unregister a subprocess when it completes."""
        try:
            self.subprocesses.remove(process)
        except ValueError:
            pass  # Process already removed
    
    def _terminate_subprocesses(self):
        """Terminate all registered subprocesses."""
        if not self.subprocesses:
            return
        
        logger.info(f"Terminating {len(self.subprocesses)} subprocesses...")
        
        # First, try graceful termination
        for process in self.subprocesses[:]:  # Copy list to avoid modification during iteration
            try:
                if process.poll() is None:  # Process is still running
                    logger.debug(f"Terminating subprocess {process.pid}")
                    process.terminate()
            except Exception as e:
                logger.debug(f"Error terminating subprocess: {e}")
        
        # Wait for graceful termination
        start_time = time.time()
        while time.time() - start_time < 10:  # Wait up to 10 seconds
            still_running = [p for p in self.subprocesses if p.poll() is None]
            if not still_running:
                break
            time.sleep(0.5)
        
        # Force kill remaining processes
        for process in self.subprocesses[:]:
            try:
                if process.poll() is None:
                    logger.debug(f"Force killing subprocess {process.pid}")
                    process.kill()
                    
                    # Also kill the entire process tree if possible
                    try:
                        if hasattr(process, 'pid') and process.pid:
                            parent = psutil.Process(process.pid)
                            children = parent.children(recursive=True)
                            
                            for child in children:
                                try:
                                    child.kill()
                                except (psutil.NoSuchProcess, psutil.AccessDenied):
                                    pass
                    except Exception as e:
                        logger.debug(f"Error killing process tree: {e}")
                        
            except Exception as e:
                logger.debug(f"Error force killing subprocess: {e}")
        
        # Clear the list
        self.subprocesses.clear()
        logger.info("Subprocess termination completed")
    
    def cleanup(self):
        """Perform cleanup operations."""
        logger.info("Performing cleanup...")
        
        # Close progress bars
        for pbar in self.progress_bars:
            try:
                pbar.close()
            except Exception as e:
                logger.debug(f"Error closing progress bar: {e}")
        
        # Terminate subprocesses
        self._terminate_subprocesses()
        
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
