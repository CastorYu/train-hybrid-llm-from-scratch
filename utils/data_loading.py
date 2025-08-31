# utils/data_loading.py
import os
import json
import glob
import logging
from pathlib import Path
from typing import Optional, List, Tuple

import torch
import polars as pl
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import GPT2Tokenizer

logger = logging.getLogger(__name__)

class HybridDataset(Dataset):
    """Dataset for loading text data from multiple file formats with multi-GPU support"""
    
    def __init__(self, 
                 data_path: str, 
                 tokenizer: GPT2Tokenizer, 
                 max_length: int, 
                 max_examples: Optional[int] = None,
                 shuffle_files: bool = False,
                 distributed: bool = False,
                 rank: int = 0,
                 world_size: int = 1):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data_path = data_path
        self.max_examples = max_examples
        self.shuffle_files = shuffle_files
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size
        
        self.file_index = self._build_file_index()
        self.total_examples = len(self.file_index)
        
        # For distributed training, each process gets a subset of the data
        if self.distributed:
            self.indices = list(range(self.rank, self.total_examples, self.world_size))
            self.total_examples = len(self.indices)
        
        logger.info(f"Dataset initialized with {self.total_examples} examples "
                   f"(rank {rank}, world size {world_size})")
    
    def _build_file_index(self) -> List[Tuple[str, int]]:
        """Build index of all available examples across files"""
        file_index = []
        example_count = 0
        
        # Find all supported file types
        file_patterns = ["*.parquet", "*.json", "*.jsonl"]
        all_files = []
        
        for pattern in file_patterns:
            all_files.extend(glob.glob(os.path.join(self.data_path, "**", pattern), recursive=True))
        
        if not all_files:
            logger.warning(f"No data files found in {self.data_path}")
            return []
        
        if self.shuffle_files:
            import random
            random.shuffle(all_files)
        
        # Index all files and their contents
        for file_path in all_files:
            try:
                if file_path.endswith('.parquet'):
                    df = pl.read_parquet(file_path)
                    row_count = df.height
                elif file_path.endswith(('.json', '.jsonl')):
                    row_count = 0
                    with open(file_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            try:
                                json.loads(line)
                                row_count += 1
                            except json.JSONDecodeError:
                                continue
                else:
                    continue
                
                for i in range(row_count):
                    if self.max_examples is None or example_count < self.max_examples:
                        file_index.append((file_path, i))
                        example_count += 1
                    else:
                        break
                
                if self.max_examples is not None and example_count >= self.max_examples:
                    break
                    
            except Exception as e:
                logger.warning(f"Error processing file {file_path}: {e}")
                continue
        
        return file_index
    
    def _load_example(self, file_path: str, example_idx: int) -> str:
        """Load a single example from file"""
        try:
            if file_path.endswith('.parquet'):
                df = pl.read_parquet(file_path)
                if example_idx < len(df):
                    # Try common text column names
                    for col_name in ['text', 'content', 'article', 'body']:
                        if col_name in df.columns:
                            text = df[col_name][example_idx]
                            if isinstance(text, str) and text.strip():
                                return text
                    # Fallback to first string column
                    for col_name in df.columns:
                        if df[col_name].dtype == pl.Utf8:
                            text = df[col_name][example_idx]
                            if isinstance(text, str) and text.strip():
                                return text
            elif file_path.endswith(('.json', '.jsonl')):
                with open(file_path, 'r', encoding='utf-8') as f:
                    for i, line in enumerate(f):
                        if i == example_idx:
                            data = json.loads(line)
                            # Try common text field names
                            for field in ['text', 'content', 'article', 'body']:
                                if field in data and isinstance(data[field], str) and data[field].strip():
                                    return data[field]
                            # Fallback to any string field
                            for key, value in data.items():
                                if isinstance(value, str) and value.strip():
                                    return value
        except Exception as e:
            logger.error(f"Error loading example {example_idx} from {file_path}: {e}")
        
        return ""  # Return empty string if no valid text found
    
    def __len__(self) -> int:
        return self.total_examples
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.distributed:
            # Map local index to global index
            global_idx = self.indices[idx]
            file_path, example_idx = self.file_index[global_idx]
        else:
            file_path, example_idx = self.file_index[idx]
        
        text = self._load_example(file_path, example_idx)
        
        if not text.strip():
            # Return padding if no text found
            return torch.full((self.max_length,), self.tokenizer.pad_token_id, dtype=torch.long)
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return encoding['input_ids'].squeeze(0)

def create_data_loaders(config: dict) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation data loaders with multi-GPU support"""
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(config['tokenizer_path'])
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create datasets
    train_dataset = HybridDataset(
        config['data_path'],
        tokenizer,
        config['max_seq_len'],
        max_examples=config.get('max_examples'),
        shuffle_files=config.get('shuffle_files', True),
        distributed=config.get('distributed', False),
        rank=config.get('local_rank', 0),
        world_size=config.get('world_size', 1)
    )
    
    val_dataset = HybridDataset(
        config['data_path'],
        tokenizer,
        config['max_seq_len'],
        max_examples=min(1000, len(train_dataset) // 10),
        shuffle_files=config.get('shuffle_files', True),
        distributed=config.get('distributed', False),
        rank=config.get('local_rank', 0),
        world_size=config.get('world_size', 1)
    )
    
    # Determine number of workers
    num_workers = min(config.get('num_workers', 0), os.cpu_count() or 1)
    
    # Create distributed samplers if using multi-GPU
    train_sampler = None
    val_sampler = None
    
    if config.get('distributed', False):
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=config['world_size'],
            rank=config['local_rank'],
            shuffle=True
        )
        
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=config['world_size'],
            rank=config['local_rank'],
            shuffle=False
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=config['device'] == 'cuda',
        persistent_workers=config.get('persistent_workers', False) and num_workers > 0,
        prefetch_factor=config.get('prefetch_factor', 2) if num_workers > 0 else None,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config['device'] == 'cuda',
        persistent_workers=config.get('persistent_workers', False) and num_workers > 0,
        prefetch_factor=config.get('prefetch_factor', 2) if num_workers > 0 else None,
        drop_last=True
    )
    
    logger.info(f"Created data loaders: {len(train_loader)} training batches, {len(val_loader)} validation batches")
    
    return train_loader, val_loader, tokenizer