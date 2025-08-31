# tests/test_gpu_config.py
import pytest
import torch
from unittest.mock import patch, MagicMock

from utils.gpu_detection import get_gpu_capabilities

def test_gpu_detection_cpu():
    """Test GPU detection when no GPU is available"""
    with patch('torch.cuda.is_available', return_value=False):
        config = get_gpu_capabilities()
        
        assert config['device'] == 'cpu'
        assert config['use_flash_attention'] == False
        assert config['precision'] == 'fp32'

def test_gpu_detection_cuda():
    """Test GPU detection when GPU is available"""
    with patch('torch.cuda.is_available', return_value=True), \
         patch('torch.cuda.get_device_properties') as mock_props:
        
        # Mock GPU properties
        mock_props.return_value = MagicMock()
        mock_props.return_value.major = 8
        mock_props.return_value.minor = 6
        mock_props.return_value.total_memory = 16 * 1024**3  # 16GB
        
        config = get_gpu_capabilities()
        
        assert config['device'] == 'cuda'
        assert config['compute_capability'] == 8.6
        assert config['total_vram_gb'] == 16.0

# tests/test_config_validation.py
import pytest

from utils.validation import validate_config, apply_config_defaults

def test_config_validation():
    """Test configuration validation"""
    config = {
        'd_model': 512,
        'n_heads': 9,  # Not divisible by d_model
        'd_ff': 256,   # Less than d_model
        'batch_size': 0,
        'learning_rate': -0.1,
    }
    
    errors = validate_config(config)
    
    # Should have multiple errors
    assert len(errors) >= 3
    assert any('d_model' in error[0] for error in errors)
    assert any('batch_size' in error[0] for error in errors)

def test_apply_config_defaults():
    """Test applying default configuration values"""
    config = {'batch_size': 8, 'learning_rate': 0.001}
    defaults = {'batch_size': 4, 'num_epochs': 3, 'learning_rate': 0.0001}
    
    result = apply_config_defaults(config, defaults)
    
    # Should use provided values over defaults
    assert result['batch_size'] == 8
    assert result['learning_rate'] == 0.001
    # Should use defaults for missing values
    assert result['num_epochs'] == 3