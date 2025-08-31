# utils/validation.py
import logging
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)

def validate_config(config: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    Validate configuration parameters
    
    Returns:
        List of (parameter, error_message) tuples for invalid parameters
    """
    errors = []
    
    # Model architecture validation
    if config['d_model'] % config['n_heads'] != 0:
        errors.append(('d_model', f"d_model ({config['d_model']}) must be divisible by n_heads ({config['n_heads']})"))
    
    if config['d_ff'] < config['d_model']:
        errors.append(('d_ff', f"d_ff ({config['d_ff']}) should be at least d_model ({config['d_model']})"))
    
    # Training parameters validation
    try:
        batch_size = float(config['batch_size'])
        if batch_size < 1:
            errors.append(('batch_size', "Batch size must be at least 1"))
    except (ValueError, TypeError):
        errors.append(('batch_size', "Batch size must be a valid number"))
    
    try:
        grad_accum_steps = float(config['gradient_accumulation_steps'])
        if grad_accum_steps < 1:
            errors.append(('gradient_accumulation_steps', "Gradient accumulation steps must be at least 1"))
    except (ValueError, TypeError):
        errors.append(('gradient_accumulation_steps', "Gradient accumulation steps must be a valid number"))
    
    try:
        learning_rate = float(config['learning_rate'])
        if learning_rate <= 0:
            errors.append(('learning_rate', "Learning rate must be positive"))
    except (ValueError, TypeError):
        errors.append(('learning_rate', "Learning rate must be a valid positive number"))
    
    try:
        num_epochs = float(config['num_epochs'])
        if num_epochs < 1:
            errors.append(('num_epochs', "Number of epochs must be at least 1"))
    except (ValueError, TypeError):
        errors.append(('num_epochs', "Number of epochs must be a valid number"))
    
    # Diffusion parameters validation
    try:
        num_diffusion_steps = float(config['num_diffusion_steps'])
        if num_diffusion_steps < 1:
            errors.append(('num_diffusion_steps', "Number of diffusion steps must be at least 1"))
    except (ValueError, TypeError):
        errors.append(('num_diffusion_steps', "Number of diffusion steps must be a valid number"))
    
    try:
        beta_start = float(config['beta_start'])
        beta_end = float(config['beta_end'])
        if beta_start >= beta_end:
            errors.append(('beta_start', "Beta start must be less than beta end"))
    except (ValueError, TypeError):
        errors.append(('beta_start', "Beta start and end must be valid numbers"))
    
    try:
        draft_length_ratio = float(config['draft_length_ratio'])
        if not (0 <= draft_length_ratio <= 1):
            errors.append(('draft_length_ratio', "Draft length ratio must be between 0 and 1"))
    except (ValueError, TypeError):
        errors.append(('draft_length_ratio', "Draft length ratio must be a valid number between 0 and 1"))
    
    # Path validation
    required_paths = ['data_path', 'tokenizer_path', 'checkpoint_path', 'log_path']
    for path_key in required_paths:
        if not config.get(path_key):
            errors.append((path_key, f"{path_key} must be specified"))
    
    return errors

def apply_config_defaults(config: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    """Apply default values to missing configuration parameters"""
    result = defaults.copy()
    result.update({k: v for k, v in config.items() if v is not None})
    return result

def check_version_compatibility():
    """Check compatibility of installed packages"""
    import pkg_resources
    from packaging import version
    
    # Define required packages and minimum versions
    requirements = {
        'torch': '1.9.0',
        'transformers': '4.15.0',
        'polars': '0.13.0',
        'tqdm': '4.60.0',
    }
    
    incompatible = []
    
    for package, min_version in requirements.items():
        try:
            installed_version = pkg_resources.get_distribution(package).version
            if version.parse(installed_version) < version.parse(min_version):
                incompatible.append((package, installed_version, min_version))
        except pkg_resources.DistributionNotFound:
            incompatible.append((package, 'not installed', min_version))
    
    return incompatible
