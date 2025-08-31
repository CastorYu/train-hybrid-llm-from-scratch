# utils/config.py
import yaml
import torch
import logging
import os
from pathlib import Path
from typing import Dict, Any
from .gpu_detection import get_gpu_capabilities, log_gpu_configuration, setup_distributed_training

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    'vocab_size': 50257,
    'n_heads': 8,
    'n_layers': 12,
    'd_ff': 3072,
    'max_seq_len': 1024,
    'dropout': 0.1,
    'num_diffusion_steps': 100,
    'beta_schedule': 'cosine',
    'beta_start': 1e-4, # Default as float literal
    'beta_end': 0.02,
    'learning_rate': 1e-4, # Default as float literal
    'num_epochs': 3,
    'warmup_steps': 1000,
    'weight_decay': 0.01,
    'gradient_clip': 1.0,
    'gradient_accumulation_steps': 4,
    'data_path': './dataset',
    'tokenizer_path': './tokenizer',
    'checkpoint_path': './checkpoints',
    'log_path': './logs',
    'validation_interval': 1000,
    'checkpoint_interval': 5000,
    'log_interval': 100,
    'num_workers': 4,
    'prefetch_factor': 2,
    'persistent_workers': True,
    'max_examples': None,
    'shuffle_files': True,
    'max_checkpoints': 5,
    'draft_length_ratio': 0.5,
    'refine_steps': 50,
    'seed': 42,
    'distributed': False,
    'local_rank': 0,
    'world_size': 1,
    'master_addr': 'localhost',
    'master_port': '12355', # Note: This might intentionally be a string
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    # GPU configuration keys
    'device_name': 'CPU',
    'compute_capability': 0.0,
    'total_vram_gb': 0.0,
    'available_vram_per_gpu_gb': [],
    'multi_gpu': False,
    'gpu_ids': [],
    'use_flash_attention': False,
    'use_fused_optimizer': False,
    'precision': 'fp32',
    'batch_size': 1,
    'd_model': 256,
    'gradient_checkpointing': True,
}

class ConfigManager:
    def __init__(self, config_path: str = None):
        self.config = DEFAULT_CONFIG.copy()
        self.gpu_config = get_gpu_capabilities()
        
        # Check for distributed environment variables
        self._detect_distributed_env()
        
        if config_path and Path(config_path).exists():
            self.load_config(config_path)
        
        # Apply GPU-specific configuration
        self.config.update({k: v for k, v in self.gpu_config.items() 
                          if k in DEFAULT_CONFIG})
        
        # Set device-specific PyTorch options
        self._set_device_options()

        # --- ADDITION FOR FIX 2: Ensure numeric types ---
        self._ensure_numeric_types()
        # --- END ADDITION ---

        # Setup distributed training if enabled
        if self.config['distributed']:
            self.device = setup_distributed_training(
                self.config['local_rank'], 
                self.config['world_size']
            )
        else:
            self.device = torch.device(self.config['device'])
        
        log_gpu_configuration(self.config)
    
    def _detect_distributed_env(self):
        """Detect distributed training environment variables"""
        # Check for standard distributed training environment variables
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = int(os.environ.get('WORLD_SIZE', 1))
        master_addr = os.environ.get('MASTER_ADDR', 'localhost')
        master_port = os.environ.get('MASTER_PORT', '12355')
        
        # Update config if distributed training is detected
        if world_size > 1:
            self.config.update({
                'distributed': True,
                'local_rank': local_rank,
                'world_size': world_size,
                'master_addr': master_addr,
                'master_port': master_port, # Keep as string if that's how env var is used
            })
    
    def load_config(self, config_path: str):
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                self.config.update(user_config)
                logger.info(f"Loaded configuration from {config_path}")
        except Exception as e:
            logger.warning(f"Failed to load config file: {e}")

    # --- ADDITION FOR FIX 2: New method ---
    def _ensure_numeric_types(self):
        """Ensure specific config values are floats."""
        # List of keys that should be floats
        # Note: 'master_port' is often intentionally a string, so we exclude it here
        # unless you specifically need it as an integer.
        float_keys = ['learning_rate', 'weight_decay', 'beta_start', 'beta_end', 'dropout']
        for key in float_keys:
            if key in self.config:
                # Try to convert string representations of numbers to float
                if isinstance(self.config[key], str):
                    try:
                        # Use float() constructor which handles '1e-4' correctly
                        self.config[key] = float(self.config[key])
                        logger.debug(f"Converted config['{key}'] from string '{self.config[key]}' to float {self.config[key]}.")
                    except ValueError:
                        logger.warning(f"Could not convert config['{key}'] ('{self.config[key]}') to float. Keeping original value.")
                # If it's an int, convert it to float for consistency if needed by downstream code
                elif isinstance(self.config[key], int):
                    self.config[key] = float(self.config[key])
                    logger.debug(f"Converted config['{key}'] from int {int(self.config[key])} to float {self.config[key]}.")
                # If it's already a float, do nothing
                elif not isinstance(self.config[key], float):
                     logger.warning(f"Config['{key}'] has unexpected type {type(self.config[key])}. Expected numeric (int/float/string). Keeping original value.")
    # --- END ADDITION ---

    def _set_device_options(self):
        """Set device-specific PyTorch options"""
        if self.config['device'] == 'cuda':
            if not self.config['distributed']:
                torch.cuda.set_device(0)
            if self.config['precision'] == 'fp16':
                torch.set_float32_matmul_precision('high')
            elif self.config['precision'] == 'bf16':
                torch.set_float32_matmul_precision('highest')
    
    def save_config(self, save_path: str):
        """Save current configuration to file"""
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    def __getitem__(self, key):
        return self.config[key]
    
    def get(self, key, default=None):
        return self.config.get(key, default)
    
    def update(self, updates: Dict[str, Any]):
        self.config.update(updates)
    
    def is_master_process(self):
        """Check if current process is the master process"""
        return not self.config['distributed'] or self.config['local_rank'] == 0
