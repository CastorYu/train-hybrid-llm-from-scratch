# utils/profiling.py
import torch
import time
import logging
from contextlib import contextmanager
from typing import Dict, Any

logger = logging.getLogger(__name__)

class PerformanceProfiler:
    """Performance profiling utilities for training and inference"""
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.metrics = {}
        self.start_times = {}
    
    @contextmanager
    def profile(self, name: str):
        """Context manager for profiling code blocks"""
        if not self.enabled:
            yield
            return
        
        start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        
        try:
            yield
        finally:
            if torch.cuda.is_available():
                end_event.record()
                torch.cuda.synchronize()
                elapsed_time = start_event.elapsed_time(end_event) / 1000  # Convert to seconds
            else:
                elapsed_time = time.time() - start_time
            
            self.metrics[name] = self.metrics.get(name, 0) + elapsed_time
    
    def start(self, name: str):
        """Start timing a section"""
        if not self.enabled:
            return
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        self.start_times[name] = time.time()
    
    def end(self, name: str):
        """End timing a section and record the duration"""
        if not self.enabled or name not in self.start_times:
            return
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        elapsed_time = time.time() - self.start_times[name]
        self.metrics[name] = self.metrics.get(name, 0) + elapsed_time
        del self.start_times[name]
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get all collected performance metrics"""
        return self.metrics.copy()
    
    def reset(self):
        """Reset all metrics"""
        self.metrics = {}
        self.start_times = {}
    
    def log_summary(self):
        """Log performance summary"""
        if not self.metrics:
            return
        
        total_time = sum(self.metrics.values())
        logger.info("=== Performance Summary ===")
        
        for name, time_spent in self.metrics.items():
            percentage = (time_spent / total_time) * 100
            logger.info(f"{name}: {time_spent:.2f}s ({percentage:.1f}%)")
        
        logger.info(f"Total: {total_time:.2f}s")
        logger.info("===========================")

# Global profiler instance
profiler = PerformanceProfiler()

def enable_profiling(enabled: bool = True):
    """Enable or disable global profiling"""
    profiler.enabled = enabled

def get_profiler() -> PerformanceProfiler:
    """Get the global profiler instance"""
    return profiler