# utils/gpu_detection.py
import torch
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

def get_gpu_capabilities() -> Dict[str, Any]:
    """Detect GPU capabilities and return optimal configuration for multi-GPU setup"""
    config = {}
    
    if not torch.cuda.is_available():
        config.update({
            'device': 'cpu',
            'use_flash_attention': False,
            'precision': 'fp32',
            'use_fused_optimizer': False,
            'gradient_checkpointing': True,
            'multi_gpu': False,
            'gpu_ids': [],
            'world_size': 1,
            'local_rank': 0
        })
        return config

    # Get available GPU count and properties
    device_count = torch.cuda.device_count()
    gpu_ids = list(range(device_count))
    
    # Get properties for the first GPU (assuming homogeneous cluster)
    device_props = torch.cuda.get_device_properties(0)
    
    # Determine compute capability
    compute_capability = float(f"{device_props.major}.{device_props.minor}")
    
    # Determine available VRAM per GPU
    total_vram = device_props.total_memory
    available_vram_per_gpu = []
    for i in range(device_count):
        torch.cuda.set_device(i)
        available_vram_per_gpu.append(torch.cuda.mem_get_info()[0])
    
    # Auto-configure based on capabilities
    config.update({
        'device': 'cuda',
        'device_name': device_props.name,
        'compute_capability': compute_capability,
        'total_vram_gb': total_vram / (1024**3),
        'available_vram_per_gpu_gb': [vram / (1024**3) for vram in available_vram_per_gpu],
        'multi_gpu': device_count > 1,
        'gpu_ids': gpu_ids,
        'world_size': device_count,
        'local_rank': 0  # Will be set by launcher
    })
    
    # Precision configuration
    if compute_capability >= 8.0:  # Ampere and newer
        config['precision'] = 'bf16'
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    elif compute_capability >= 7.0:  # Volta and Turing
        config['precision'] = 'fp16'
    else:
        config['precision'] = 'fp32'
    
    # Flash Attention support
    config['use_flash_attention'] = compute_capability >= 8.0 and device_count <= 4
    
    # Fused optimizer support
    config['use_fused_optimizer'] = hasattr(torch.optim, 'AdamW') and compute_capability >= 7.0
    
    # Memory optimization settings
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Configure batch size based on available VRAM
    avg_vram_gb = sum(available_vram_per_gpu) / len(available_vram_per_gpu) / (1024**3)
    if avg_vram_gb >= 40:  # A100 40GB/80GB
        config['batch_size'] = 16
        config['d_model'] = 1024
    elif avg_vram_gb >= 24:  # RTX 4090/3090
        config['batch_size'] = 8
        config['d_model'] = 768
    elif avg_vram_gb >= 16:  # V100/RTX 4080
        config['batch_size'] = 4
        config['d_model'] = 512
    else:  # P100/other GPUs
        config['batch_size'] = 2
        config['d_model'] = 256
        config['use_flash_attention'] = False  # Disable on older GPUs
    
    # Enable gradient checkpointing for memory savings
    config['gradient_checkpointing'] = True
    
    return config

def setup_distributed_training(local_rank: int, world_size: int):
    """Initialize distributed training environment"""
    torch.cuda.set_device(local_rank)
    
    # Initialize the process group
    torch.distributed.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=local_rank
    )
    
    # Set device
    device = torch.device(f'cuda:{local_rank}')
    
    # Setup synchronization
    torch.distributed.barrier()
    
    return device

def log_gpu_configuration(config: Dict[str, Any]):
    """Log GPU configuration details with multi-GPU support"""
    logger.info("=== GPU Configuration ===")
    logger.info(f"Device: {config.get('device_name', 'CPU')}")
    
    if config['device'] == 'cuda':
        logger.info(f"Compute Capability: {config['compute_capability']}")
        logger.info(f"GPU Count: {config['world_size']}")
        logger.info(f"GPU IDs: {config['gpu_ids']}")
        logger.info(f"Total VRAM per GPU: {config['total_vram_gb']:.1f} GB")
        logger.info(f"Available VRAM per GPU: {[f'{v:.1f} GB' for v in config['available_vram_per_gpu_gb']]}")
    
    logger.info(f"Multi-GPU: {config['multi_gpu']}")
    logger.info(f"Precision: {config['precision']}")
    logger.info(f"Flash Attention: {config['use_flash_attention']}")
    logger.info(f"Fused Optimizer: {config['use_fused_optimizer']}")
    logger.info(f"Batch Size: {config['batch_size']}")
    logger.info(f"Model Dimension: {config['d_model']}")
    logger.info("=========================")