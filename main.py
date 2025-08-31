# main.py
#!/usr/bin/env python3
import torch
import logging
import argparse
import os
from pathlib import Path

from utils.config import ConfigManager
from utils.logging_setup import setup_logging
from utils.validation import validate_config, check_version_compatibility
from utils.monitoring import ResourceMonitor, setup_error_handling
from utils.profiling import enable_profiling, get_profiler
from models.diffusion_trainer import DiffusionTrainer
from utils.data_loading import create_data_loaders
from utils.sampling import HybridSampler

def parse_args():
    """Parse command line arguments with multi-GPU support"""
    parser = argparse.ArgumentParser(description="Train hybrid autoregressive-diffusion model")
    
    parser.add_argument(
        '--config', 
        type=str, 
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--resume', 
        type=str, 
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    parser.add_argument(
        '--profile', 
        action='store_true',
        help='Enable performance profiling'
    )
    
    parser.add_argument(
        '--validate-only', 
        action='store_true',
        help='Only validate configuration and exit'
    )
    
    parser.add_argument(
        '--sample-only', 
        action='store_true',
        help='Only generate samples from existing model'
    )
    
    parser.add_argument(
        '--local_rank', 
        type=int, 
        default=0,
        help='Local rank for distributed training'
    )
    
    return parser.parse_args()

def main():
    """Main training function with multi-GPU support"""
    # Parse command line arguments
    args = parse_args()
    
    # Setup error handling
    setup_error_handling()
    
    # Initialize configuration
    config_manager = ConfigManager(args.config)
    config = config_manager.config
    
    # Setup logging (only on master process)
    if config_manager.is_master_process():
        setup_logging(config['log_path'], "INFO")
    logger = logging.getLogger(__name__)
    
    # Enable profiling if requested
    enable_profiling(args.profile)
    
    # Check version compatibility (only on master process)
    if config_manager.is_master_process():
        incompatible = check_version_compatibility()
        if incompatible:
            logger.warning("Version compatibility issues found:")
            for package, installed, required in incompatible:
                logger.warning(f"  {package}: {installed} (requires {required}+)")
    
    # Validate configuration (only on master process)
    if config_manager.is_master_process():
        config_errors = validate_config(config)
        if config_errors:
            logger.error("Configuration validation failed:")
            for param, error in config_errors:
                logger.error(f"  {param}: {error}")
            
            if args.validate_only:
                return
            else:
                logger.error("Fix configuration errors before proceeding")
                return
    
    if args.validate_only and config_manager.is_master_process():
        logger.info("Configuration validation passed")
        return
    
    # Log configuration details (only on master process)
    if config_manager.is_master_process():
        logger.info("Starting hybrid model training")
        logger.info(f"PyTorch version: {torch.__version__}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            logger.info(f"CUDA version: {torch.version.cuda}")
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Initialize resource monitor
    resource_monitor = ResourceMonitor()
    
    try:
        # Create data loaders and tokenizer
        train_loader, val_loader, tokenizer = create_data_loaders(config)
        
        # Initialize trainer
        trainer = DiffusionTrainer(config)
        
        # Resume from checkpoint if specified
        if args.resume:
            trainer.load_checkpoint(args.resume)
        
        if args.sample_only and config_manager.is_master_process():
            # Only generate samples (only on master process)
            sampler = HybridSampler(
                trainer.ar_model, 
                trainer.diffusion_model, 
                trainer.diffusion, 
                tokenizer, 
                config
            )
            
            samples = sampler.sample(
                prompt="The future of AI is",
                seq_length=100,
                num_samples=3
            )
            
            for i, sample in enumerate(samples):
                logger.info(f"Sample {i+1}:\n{sample}\n")
            
            return
        
        # Train model
        trainer.train(train_loader, val_loader, args.resume)
        
        # Generate samples after training (only on master process)
        if config_manager.is_master_process():
            sampler = HybridSampler(
                trainer.ar_model, 
                trainer.diffusion_model, 
                trainer.diffusion, 
                tokenizer, 
                config
            )
            
            samples = sampler.sample(
                prompt="The future of AI is",
                seq_length=100,
                num_samples=3
            )
            
            for i, sample in enumerate(samples):
                logger.info(f"Sample {i+1}:\n{sample}\n")
                
    except torch.cuda.OutOfMemoryError as e:
        logger.error("CUDA out of memory error")
        if resource_monitor.handle_oom(e, config):
            logger.info("Retrying with reduced memory configuration")
            # Could implement retry logic here
        else:
            raise
    
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise
    
    finally:
        # Log profiling summary (only on master process)
        if args.profile and config_manager.is_master_process():
            get_profiler().log_summary()
        
        logging.shutdown()

if __name__ == "__main__":
    main()