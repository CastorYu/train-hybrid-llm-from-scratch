import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

# Import TimeEmbedding from autoregressive module
# Make sure the path is correct relative to this file
from .autoregressive import TimeEmbedding, TransformerBlock

logger = logging.getLogger(__name__)

class DiffusionModel(nn.Module):
    """Diffusion model for text refinement"""
    
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, 
                 d_ff: int, max_seq_len: int, dropout: float, num_diffusion_steps: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model  # Store d_model for potential use within the model
        self.max_seq_len = max_seq_len
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding (precomputed)
        self.register_buffer('positional_encoding', self.precompute_position_encoding(max_seq_len, d_model))
        
        # Time embedding
        self.time_embedding = TimeEmbedding(d_model)
        # Time MLP to process time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model)
        )
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout, d_model) # Assuming d_model is context_dim for TimeEmbedding in TransformerBlock
            for _ in range(n_layers)
        ])
        
        # Output layer to predict noise (or x0) - typically 2 * d_model for mean and logvar if predicting both
        self.norm = nn.LayerNorm(d_model)
        self.to_output = nn.Linear(d_model, 2 * d_model) # Output mean and (log)variance for each dimension
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Initialized diffusion model with {n_layers} layers and {sum(p.numel() for p in self.parameters()):,} parameters")
    
    def precompute_position_encoding(self, max_seq_len: int, d_model: int) -> torch.Tensor:
        """Precompute sinusoidal positional encodings"""
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_seq_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe
    
    def _init_weights(self):
        """Initialize model weights using Xavier uniform for Linear/Embedding layers"""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                if hasattr(module, 'weight') and module.weight is not None:
                    nn.init.xavier_uniform_(module.weight)
                if hasattr(module, 'bias') and module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Special initialization for time MLP layers
        for module in self.time_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the diffusion model.
        Args:
            x: Input tensor. Can be token IDs (LongTensor) or embeddings (FloatTensor).
            t: Timestep tensor (LongTensor).
        Returns:
            torch.Tensor: Output tensor, typically noise prediction or x0 prediction,
                          shape [batch_size, seq_len, 2 * d_model].
        """
        # Handle both token IDs and pre-computed embeddings
        if x.dtype in (torch.long, torch.int):
            x_emb = self.token_embedding(x) # Convert token IDs to embeddings
        elif x.dtype in (torch.float32, torch.float16, torch.bfloat16):
            x_emb = x # Assume x is already embeddings
        else:
            raise TypeError(f"Unsupported input dtype for x: {x.dtype}")
        
        # Add positional encoding to the embeddings
        # Ensure positional encoding matches the sequence length of x_emb
        x_emb = x_emb + self.positional_encoding[:, :x_emb.size(1), :]
        
        # Process the timestep embedding
        t_emb = self.time_embedding(t) # Get time embedding
        t_emb = self.time_mlp(t_emb)   # Process it through the MLP
        
        # Apply transformer layers sequentially, passing the processed time embedding
        for layer in self.layers:
            x_emb = layer(x_emb, t_emb) # Pass t_emb as context to each layer
        
        # Final normalization and projection to output space (e.g., noise prediction)
        x_emb = self.norm(x_emb)
        output_combined = self.to_output(x_emb) # Shape: [batch_size, seq_len, 2 * d_model]
        
        return output_combined

class DiffusionProcess:
    """Handles the mathematical aspects of the diffusion (forward) and denoising (reverse) processes."""
    
    def __init__(self, num_diffusion_steps: int, vocab_size: int, d_model: int, device: str, beta_schedule: str = 'cosine'):
        """
        Initializes the diffusion process parameters.
        Args:
            num_diffusion_steps (int): Total number of diffusion steps (T).
            vocab_size (int): Size of the vocabulary (used for potential clipping/constraints).
            d_model (int): Dimension of the model embeddings (needed for slicing model outputs).
            device (str): Device to place tensors on (e.g., 'cpu', 'cuda').
            beta_schedule (str): Type of beta schedule ('linear' or 'cosine').
        """
        self.num_diffusion_steps = num_diffusion_steps
        self.vocab_size = vocab_size
        self.device = device
        # --- CRITICAL FIX: Store d_model ---
        self.d_model = d_model # This was missing, causing the AttributeError
        
        # Setup beta schedule (variance of noise added at each step)
        if beta_schedule == 'linear':
            self.betas = torch.linspace(1e-4, 0.02, num_diffusion_steps, device=self.device)
        elif beta_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(num_diffusion_steps).to(self.device)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        # Precompute useful diffusion parameters
        self.alphas = 1.0 - self.betas                             # alpha_t = 1 - beta_t
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)        # \bar{alpha}_t = \prod_{s=1}^t alpha_s
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)         # \sqrt{\bar{alpha}_t}
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars) # \sqrt{1 - \bar{alpha}_t}
        
        # For computing posterior q(x_{t-1} | x_t, x_0)
        self.alphas_cumprod_prev = F.pad(self.alpha_bars[:-1], (1, 0), value=1.0) # \bar{alpha}_{t-1}, with \bar{alpha}_0 = 1
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)   # 1 / \sqrt{alpha_t}
        # Posterior variance \tilde{beta}_t = beta_t * (1 - \bar{alpha}_{t-1}) / (1 - \bar{alpha}_t)
        self.posterior_variance = (self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alpha_bars))
        # Clamp posterior variance to avoid very small/negative values
        self.posterior_variance = torch.clamp(self.posterior_variance, min=1e-20)
        
        logger.info(f"Initialized diffusion process with {num_diffusion_steps} steps")

    def _cosine_beta_schedule(self, num_diffusion_steps: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine beta schedule as proposed in Improved DDPM.
        Args:
            num_diffusion_steps (int): Total number of diffusion steps.
            s (float): Small offset to prevent beta_t from being too small initially.
        Returns:
            torch.Tensor: Tensor of beta values for each timestep.
        """
        steps = num_diffusion_steps + 1
        x = torch.linspace(0, num_diffusion_steps, steps, device=self.device)
        # Calculate cumulative product of alphas based on cosine function
        alphas_cumprod = torch.cos(((x / num_diffusion_steps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0] # Normalize
        # Derive betas from the cumulative product
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        # Clamp betas to a reasonable range
        return torch.clip(betas, 0.0001, 0.9999)
    
    def sample_xt(self, x0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample noisy data point x_t given x_0 and timestep t (Forward process).
        Args:
            x0 (torch.Tensor): Original clean data (e.g., embeddings), shape [batch_size, seq_len, d_model].
            t (torch.Tensor): Timestep indices, shape [batch_size].
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (x_t, noise) - Noisy sample and the noise added.
        """
        batch_size = x0.shape[0]
        # Get \bar{alpha}_t for the given timesteps
        alpha_bar_t = self.alpha_bars[t] # Shape: [batch_size]
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t).view(-1, 1, 1) # Reshape for broadcasting: [batch_size, 1, 1]
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t).view(-1, 1, 1) # [batch_size, 1, 1]
        
        # Sample standard normal noise with the same shape as x0
        noise = torch.randn_like(x0, dtype=torch.float32) # Ensure noise is float32
        
        # Compute x_t = sqrt(\bar{alpha}_t) * x_0 + sqrt(1 - \bar{alpha}_t) * noise
        xt = sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise
        return xt, noise
    
    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        """Sample random timesteps for training."""
        return torch.randint(0, self.num_diffusion_steps, (batch_size,), device=self.device)
    
    def p_sample(self, model: nn.Module, xt: torch.Tensor, t: torch.Tensor, 
                 guidance_scale: float = 1.0) -> torch.Tensor:
        """
        Sample x_{t-1} from the reverse process p(x_{t-1} | x_t) using the trained model.
        Implements DDPM-like sampling.
        Args:
            model (nn.Module): The trained diffusion model (e.g., DiffusionModel instance).
            xt (torch.Tensor): Noisy data at timestep t, shape [batch_size, seq_len, d_model].
            t (torch.Tensor): Current timestep indices, shape [batch_size].
            guidance_scale (float): Scale for classifier-free guidance (if implemented).
        Returns:
            torch.Tensor: Denoised sample x_{t-1}, shape [batch_size, seq_len, d_model].
        """
        model.eval() # Set model to evaluation mode
        with torch.no_grad(): # Disable gradient computation for sampling
            # Get model prediction (potentially noise or x0)
            model_output = model(xt, t) # Shape: [batch_size, seq_len, 2 * d_model]
            
            # --- CRITICAL FIX: Use self.d_model to slice the relevant part ---
            # Assuming the first d_model dimensions are the noise prediction
            noise_pred = model_output[:, :, :self.d_model] # Shape: [batch_size, seq_len, d_model]
            
            # --- Apply classifier-free guidance if scale > 1 ---
            if guidance_scale > 1.0:
                # Get unconditional prediction (often using a specific timestep or context)
                # Using num_diffusion_steps - 1 as a proxy for unconditional generation timestep
                unconditional_t = torch.full_like(t, self.num_diffusion_steps - 1)
                unconditional_output = model(xt, unconditional_t)
                unconditional_noise_pred = unconditional_output[:, :, :self.d_model] # Shape: [batch_size, seq_len, d_model]
                
                # Apply guidance: noise_pred_guided = noise_pred_uncond + scale * (noise_pred_cond - noise_pred_uncond)
                noise_pred = unconditional_noise_pred + guidance_scale * (noise_pred - unconditional_noise_pred)
            
            # --- Compute posterior mean and variance for the reverse step ---
            # Reshape coefficients for broadcasting: [batch_size, 1, 1]
            sqrt_recip_alpha_t = self.sqrt_recip_alphas[t].view(-1, 1, 1)
            sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1)
            alpha_t = self.alphas[t].view(-1, 1, 1)
            
            # Predict x0 (original data) from xt and noise prediction
            # x0_pred = (xt - sqrt(1 - \bar{alpha}_t) * noise_pred) / sqrt(\bar{alpha}_t)
            # Simplified using sqrt_recip_alpha_t = 1/sqrt(alpha_t) and sqrt_one_minus_alpha_bar_t
            x0_pred = sqrt_recip_alpha_t * (xt - sqrt_one_minus_alpha_bar_t * noise_pred)
            # Optional: Clamp predicted x0 to a reasonable range if needed (e.g., based on embedding norms)
            # x0_pred = torch.clamp(x0_pred, -1.0, 1.0) # Example clamping

            
            # Compute the posterior mean E[x_{t-1} | xt]
            # mu_t(x_t) = (sqrt(alpha_t) * (1 - \bar{alpha}_{t-1}) * x_t + sqrt(\bar{alpha}_{t-1}) * (1 - alpha_t) * x0_pred) / (1 - \bar{alpha}_t)
            # Simplified form often used:
            posterior_mean = (
                sqrt_recip_alpha_t * # 1 / sqrt(alpha_t)
                (xt - (1.0 - alpha_t) * noise_pred / sqrt_one_minus_alpha_bar_t) # Part involving xt and noise_pred
            )
            
            # --- Final step: Determine output based on timestep ---
            # If t=0, we are at the final step, return the predicted x0 (or a deterministic function of it)
            if (t == 0).all():
                return x0_pred # Return the predicted clean sample
            
            # For t > 0, sample from the posterior distribution
            noise = torch.randn_like(xt) # Sample standard normal noise
            posterior_variance_t = self.posterior_variance[t].view(-1, 1, 1) # Get variance for timestep t
            # x_{t-1} = posterior_mean + sqrt(posterior_variance) * noise
            return posterior_mean + torch.sqrt(posterior_variance_t) * noise

# --- End of file ---