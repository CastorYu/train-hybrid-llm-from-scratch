# models/autoregressive.py
import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

logger = logging.getLogger(__name__)

class TimeEmbedding(nn.Module):
    """Time embedding for diffusion models"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = time.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=1)

class TransformerBlock(nn.Module):
    """Transformer block with time embedding support"""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, time_emb_dim: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # Feed-forward network
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        # Normalization layers
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout_layer = nn.Dropout(dropout)
        
        # Time embedding projection
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        )
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        # Add time embedding
        time_emb = self.time_mlp(time_emb).unsqueeze(1)
        x = x + time_emb
        
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = x + self.dropout_layer(attn_out)
        x = self.norm1(x)
        
        # Feed-forward
        ff_out = self.feed_forward(x)
        x = x + self.dropout_layer(ff_out)
        x = self.norm2(x)
        
        return x

class AutoregressiveModel(nn.Module):
    """Autoregressive language model for text generation"""
    
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, 
                 d_ff: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.register_buffer('positional_encoding', self.precompute_position_encoding(max_seq_len, d_model))
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout, d_model)
            for _ in range(n_layers)
        ])
        
        # Output layers
        self.norm = nn.LayerNorm(d_model)
        self.to_logits = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Initialized autoregressive model with {n_layers} layers and {sum(p.numel() for p in self.parameters()):,} parameters")
    
    def precompute_position_encoding(self, max_seq_len: int, d_model: int) -> torch.Tensor:
        """Precompute sinusoidal positional encodings"""
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_seq_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                if hasattr(module, 'weight') and module.weight is not None:
                    nn.init.xavier_uniform_(module.weight)
                if hasattr(module, 'bias') and module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Embed tokens
        x_emb = self.token_embedding(x)
        
        # Add positional encoding
        x_emb = x_emb + self.positional_encoding[:, :x_emb.size(1), :]
        
        # Dummy time embedding for compatibility
        if t is None:
            t = torch.zeros(x.size(0), self.d_model, device=x.device)
        
        # Apply transformer layers
        for layer in self.layers:
            x_emb = layer(x_emb, t)
        
        # Final normalization and output
        x_emb = self.norm(x_emb)
        logits = self.to_logits(x_emb)
        
        return logits