#!/bin/bash
# scripts/launch_multigpu.sh

# Set default values
CONFIG_PATH="config.yaml"
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
MASTER_PORT=12355

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_PATH="$2"
            shift
            shift
            ;;
        --gpus)
            NUM_GPUS="$2"
            shift
            shift
            ;;
        --port)
            MASTER_PORT="$2"
            shift
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Check if GPUs are available
if [ "$NUM_GPUS" -eq 0 ]; then
    echo "No GPUs found. Please check your NVIDIA driver installation."
    exit 1
fi

echo "Launching training on $NUM_GPUS GPUs with config: $CONFIG_PATH"

# Set environment variables for distributed training
export MASTER_ADDR=localhost
export MASTER_PORT=$MASTER_PORT
export WORLD_SIZE=$NUM_GPUS

# Launch distributed training
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    main.py \
    --config $CONFIG_PATH

echo "Training completed."