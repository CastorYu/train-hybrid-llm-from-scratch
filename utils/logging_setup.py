# utils/logging_setup.py
import logging
import sys
from pathlib import Path
from typing import Optional

def setup_logging(log_path: str, level: str = "INFO") -> logging.Logger:
    """Setup comprehensive logging configuration"""
    log_level = getattr(logging, level.upper())
    
    # Create log directory if it doesn't exist
    Path(log_path).mkdir(parents=True, exist_ok=True)
    
    # Create formatters
    console_format = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    file_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_format)
    root_logger.addHandler(console_handler)
    
    # File handler
    file_handler = logging.FileHandler(Path(log_path) / 'training.log')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_format)
    root_logger.addHandler(file_handler)
    
    # Set specific levels for noisy libraries
    logging.getLogger('torch').setLevel(logging.WARNING)
    logging.getLogger('transformers').setLevel(logging.WARNING)
    
    return root_logger