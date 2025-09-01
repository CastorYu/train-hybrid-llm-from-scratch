# Hybrid Autoregressive-Diffusion Language Model

A PyTorch implementation of a hybrid language model that combines autoregressive generation with diffusion-based refinement for high-quality text generation.

## Overview

This project implements a novel hybrid architecture that uses:
- **Autoregressive Model**: Generates draft text sequences quickly
- **Diffusion Model**: Refines and improves the draft text through iterative denoising
- **Multi-GPU Support**: Distributed training capabilities for scaling to multiple GPUs

The hybrid approach combines the speed of autoregressive generation with the quality improvements of diffusion models, resulting in better text generation performance.

## Features

- 🚀 **Hybrid Architecture**: Combines autoregressive and diffusion models
- ⚡ **Multi-GPU Training**: Distributed Data Parallel (DDP) support
- 📊 **Performance Monitoring**: Resource monitoring and profiling
- 🔧 **Configurable**: Extensive configuration options
- 📝 **Multiple Data Formats**: Supports Parquet, JSON, JSONL files
- 🎯 **Quality Improvements**: Diffusion refinement for better text quality

## Installation

### Prerequisites

- Python 3.8+
- CUDA-enabled GPU (recommended)
- PyTorch with CUDA support

### Dependencies

Install the required packages:

```bash
pip install torch>=1.9.0 transformers>=4.15.0 polars>=0.13.0 tqdm>=4.60.0
```

Or create a `requirements.txt` file with:

```
torch>=1.9.0
transformers>=4.15.0
polars>=0.13.0
tqdm>=4.60.0
```

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/CastorYu/train-hybrid-llm-from-scratch.git
cd train-hybrid-llm-from-scratch
```

### 2. Prepare Data

Place your training data in the `dataset/` directory. Supported formats:
- Parquet files (`*.parquet`)
- JSON files (`*.json`)
- JSONL files (`*.jsonl`)

Data should contain text content in columns like `text`, `content`, `article`, or `body`.

### 3. Configure Tokenizer

The project uses GPT-2 tokenizer by default. Place your tokenizer files in the `tokenizer/` directory with:
- `tokenizer.json`
- `vocab.json`
- `merges.txt`
- `tokenizer_config.json`

### 4. Configure Training

Edit `config.yaml` to set your training parameters:

```yaml
# Model Architecture
vocab_size: 50257
d_model: 64
n_heads: 2
n_layers: 2
d_ff: 256
max_seq_len: 128
dropout: 0.1
num_diffusion_steps: 100

# Training Parameters
learning_rate: 1e-4
num_epochs: 10
batch_size: 32
warmup_steps: 1000
weight_decay: 0.01
gradient_clip: 1.0

# Data Paths
data_path: ./dataset
tokenizer_path: ./tokenizer
checkpoint_path: ./checkpoints
log_path: ./logs
```

### 5. Start Training

```bash
python main.py --config config.yaml
```

For multi-GPU training:

```bash
python -m torch.distributed.launch --nproc_per_node=4 main.py --config config.yaml
```

## Usage Examples

### Basic Training

```bash
# Train with default configuration
python main.py

# Train with custom configuration
python main.py --config custom_config.yaml

# Resume from checkpoint
python main.py --resume checkpoints/hybrid_model_step_5000.pt

# Enable profiling
python main.py --profile
```

### Validation Only

```bash
# Validate configuration without training
python main.py --validate-only
```

### Sampling Only

```bash
# Generate samples from trained model
python main.py --sample-only --resume checkpoints/hybrid_model_final.pt
```

## Configuration Options

### Model Architecture
- `vocab_size`: Vocabulary size (default: 50257)
- `d_model`: Model dimension (default: 64)
- `n_heads`: Number of attention heads (default: 2)
- `n_layers`: Number of transformer layers (default: 2)
- `d_ff`: Feed-forward dimension (default: 256)
- `max_seq_len`: Maximum sequence length (default: 128)
- `dropout`: Dropout rate (default: 0.1)
- `num_diffusion_steps`: Number of diffusion steps (default: 100)

### Training Parameters
- `learning_rate`: Learning rate (default: 1e-4)
- `num_epochs`: Number of training epochs (default: 10)
- `warmup_steps`: Learning rate warmup steps (default: 1000)
- `weight_decay`: Weight decay (default: 0.01)
- `gradient_clip`: Gradient clipping value (default: 1.0)
- `gradient_accumulation_steps`: Gradient accumulation steps (default: 1)
- `draft_length_ratio`: Ratio of draft to full sequence (default: 0.5)
- `refine_steps`: Number of refinement steps (default: 50)

### Data Loading
- `data_path`: Path to training data (default: ./dataset)
- `tokenizer_path`: Path to tokenizer (default: ./tokenizer)
- `max_examples`: Maximum number of training examples (default: 250)
- `shuffle_files`: Whether to shuffle data files (default: true)
- `num_workers`: Number of data loading workers (default: 4)
- `prefetch_factor`: Prefetch factor for data loading (default: 2)
- `persistent_workers`: Whether to use persistent workers (default: true)

### Checkpointing and Logging
- `checkpoint_path`: Path for saving checkpoints (default: ./checkpoints)
- `log_path`: Path for logging (default: ./logs)
- `validation_interval`: Validation interval in steps (default: 1000)
- `checkpoint_interval`: Checkpoint interval in steps (default: 5000)
- `log_interval`: Logging interval in steps (default: 100)
- `max_checkpoints`: Maximum number of checkpoints to keep (default: 2)

### Performance Optimization
- `use_flash_attention`: Use flash attention (default: true)
- `use_fused_optimizer`: Use fused optimizer (default: true)
- `gradient_checkpointing`: Use gradient checkpointing (default: true)
- `precision`: Training precision (fp16/bf16/fp32) (default: fp16)

### Multi-GPU Settings
- `distributed`: Enable distributed training (default: false)
- `local_rank`: Local rank for distributed training (default: 0)
- `world_size`: World size for distributed training (default: 1)
- `master_addr`: Master address for distributed training (default: localhost)
- `master_port`: Master port for distributed training (default: 12355)

## Project Structure

```
train-hybrid-llm-from-scratch/
├── main.py                 # Main training script
├── config.yaml            # Configuration file
├── LICENSE.txt           # License information
├── .gitignore           # Git ignore file
├── .gitattributes        # Git attributes
│
├── models/               # Model implementations
│   ├── autoregressive.py # Autoregressive model
│   ├── diffusion.py      # Diffusion model
│   ├── diffusion_trainer.py # Training logic
│   └── profiling.py      # Performance profiling
│
├── utils/               # Utility modules
│   ├── config.py        # Configuration management
│   ├── data_loading.py # Data loading utilities
│   ├── gpu_detection.py # GPU detection
│   ├── logging_setup.py # Logging configuration
│   ├── monitoring.py    # Resource monitoring
│   ├── profiling.py     # Performance profiling
│   ├── sampling.py      # Text sampling utilities
│   └── validation.py    # Configuration validation
│
├── scripts/             # Utility scripts
│   └── launch_multigpu.sh # Multi-GPU launch script
│
├── tests/               # Test files
│   └── test_gpu_config.py # GPU configuration tests
│
├── dataset/             # Training data directory
│   ├── train/          # Training data
│   └── validation/     # Validation data
│
├── tokenizer/          # Tokenizer files
│   ├── config.json
│   ├── merges.txt
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── vocab.json
│
├── checkpoints/        # Model checkpoints
├── logs/              # Training logs
└── README.md          # This file
```

## Training Process

The hybrid training process consists of two main components:

### 1. Autoregressive Training
- Generates draft text sequences
- Uses standard next-token prediction
- Trained on shorter sequences for efficiency

### 2. Diffusion Training
- Refines the draft text through iterative denoising
- Uses noise prediction objective
- Trained on full sequences for quality improvement

### Hybrid Sampling
During inference:
1. Autoregressive model generates draft text
2. Diffusion model refines the draft through multiple steps
3. Final output combines speed and quality benefits

## Multi-GPU Training

The project supports distributed training using PyTorch's Distributed Data Parallel (DDP). To enable multi-GPU training:

1. Set `distributed: true` in your configuration
2. Use the provided launch script or PyTorch's distributed launcher

Example for 4 GPUs:
```bash
python -m torch.distributed.launch --nproc_per_node=4 main.py --config config.yaml
```

## Performance Tips

1. **Use Flash Attention**: Enable `use_flash_attention: true` for faster attention computation
2. **Mixed Precision**: Use `precision: fp16` for faster training with minimal quality loss
3. **Gradient Checkpointing**: Enable `gradient_checkpointing: true` to reduce memory usage
4. **Fused Optimizer**: Use `use_fused_optimizer: true` for faster optimizer steps
5. **Data Loading**: Adjust `num_workers` and `prefetch_factor` for optimal data loading performance

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch size
   - Enable gradient checkpointing
   - Use mixed precision training

2. **Configuration Errors**:
   - Run `python main.py --validate-only` to check configuration
   - Ensure all required paths exist

3. **Multi-GPU Issues**:
   - Ensure all GPUs are accessible
   - Check firewall settings for distributed communication

### Logging and Monitoring

The project includes comprehensive logging and monitoring:
- Training progress is logged to `logs/`
- Resource usage is monitored during training
- Performance profiling can be enabled with `--profile`

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE.txt](LICENSE.txt) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{hybrid_llm_2024,
  title = {Hybrid Autoregressive-Diffusion Language Model},
  author = {Castor Yu},
  year = {2024},
  url = {https://github.com/CastorYu/train-hybrid-llm-from-scratch}
}
```

## Acknowledgments

- Inspired by recent advances in diffusion models for text
- Built on PyTorch and Hugging Face Transformers
- Multi-GPU support powered by PyTorch DDP

## Support

For questions and support:
- Open an issue on GitHub
- Check the documentation in this README
- Review the code comments for implementation details

---

Happy training! 🚀
