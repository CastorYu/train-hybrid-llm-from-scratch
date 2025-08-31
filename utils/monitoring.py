# utils/monitoring.py
import torch
import psutil
import logging
import time
from typing import Dict, Any

logger = logging.getLogger(__name__)

class ResourceMonitor:
    """Monitor system resources and handle out-of-memory conditions"""
    
    def __init__(self, check_interval: int = 100):
        self.check_interval = check_interval
        self.last_check = 0
        self.oom_count = 0
        self.max_oom_retries = 3
    
    def check_resources(self, step: int) -> Dict[str, Any]:
        """Check system resources and return metrics"""
        if step - self.last_check < self.check_interval:
            return {}
        
        self.last_check = step
        metrics = {}
        
        # GPU metrics
        if torch.cuda.is_available():
            metrics.update({
                'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,
                'gpu_memory_reserved': torch.cuda.memory_reserved() / 1024**3,
                'gpu_utilization': self._get_gpu_utilization(),
            })
        
        # CPU and system metrics
        metrics.update({
            'cpu_percent': psutil.cpu_percent(),
            'memory_percent': psutil.virtual_memory().percent,
            'disk_io': self._get_disk_io(),
        })
        
        logger.debug(f"Resource metrics: {metrics}")
        return metrics
    
    def _get_gpu_utilization(self) -> float:
        """Get GPU utilization percentage"""
        try:
            # This works on NVIDIA GPUs with nvidia-smi
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return utilization.gpu
        except (ImportError, AttributeError):
            return 0.0  # Fallback if pynvml not available
    
    def _get_disk_io(self) -> Dict[str, float]:
        """Get disk I/O statistics"""
        disk_io = psutil.disk_io_counters()
        return {
            'read_mb': disk_io.read_bytes / 1024**2 if disk_io else 0,
            'write_mb': disk_io.write_bytes / 1024**2 if disk_io else 0,
        }
    
    def handle_oom(self, exception: Exception, config: Dict[str, Any]) -> bool:
        """
        Handle out-of-memory error by adjusting configuration
        
        Returns:
            True if should retry, False if should give up
        """
        self.oom_count += 1
        
        if self.oom_count > self.max_oom_retries:
            logger.error("Maximum OOM retries exceeded. Giving up.")
            return False
        
        logger.warning(f"Out of memory detected (attempt {self.oom_count}/{self.max_oom_retries})")
        
        # Adjust configuration to reduce memory usage
        if config['batch_size'] > 1:
            config['batch_size'] = max(1, config['batch_size'] // 2)
            logger.info(f"Reduced batch size to {config['batch_size']}")
        elif config['gradient_accumulation_steps'] > 1:
            config['gradient_accumulation_steps'] *= 2
            logger.info(f"Increased gradient accumulation steps to {config['gradient_accumulation_steps']}")
        else:
            logger.error("Cannot reduce memory usage further")
            return False
        
        # Clear GPU memory
        torch.cuda.empty_cache()
        
        return True

def setup_error_handling():
    """Setup global error handling for the application"""
    import signal
    import sys
    
    def signal_handler(sig, frame):
        logger.info(f"Received signal {sig}. Shutting down gracefully...")
        sys.exit(0)
    
    def exception_handler(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            signal_handler(signal.SIGINT, None)
            return
        
        logger.error("Uncaught exception:", exc_info=(exc_type, exc_value, exc_traceback))
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Set exception handler
    sys.excepthook = exception_handler