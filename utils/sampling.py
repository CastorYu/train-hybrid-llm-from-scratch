# utils/sampling.py
import torch
import logging
import numpy as np
from tqdm import tqdm
from typing import List, Optional
from transformers import GPT2Tokenizer
import torch.nn.functional as F

logger = logging.getLogger(__name__)

class HybridSampler:
    """Sampling utilities for hybrid autoregressive-diffusion models"""
    
    def __init__(self, ar_model, diffusion_model, diffusion_process, tokenizer, config):
        self.ar_model = ar_model
        self.diffusion_model = diffusion_model
        self.diffusion = diffusion_process
        self.tokenizer = tokenizer
        self.config = config
        self.device = config['device']
        
    def sample(self, 
               prompt: Optional[str] = None,
               seq_length: int = 100,
               num_samples: int = 1,
               temperature: float = 1.0,
               top_k: int = 50,
               top_p: float = 0.9,
               guidance_scale: float = 2.0,
               draft_length_ratio: float = 0.5) -> List[str]:
        """
        Generate text samples using hybrid autoregressive-diffusion approach
        
        Args:
            prompt: Optional starting prompt
            seq_length: Total sequence length to generate
            num_samples: Number of samples to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
            guidance_scale: Classifier-free guidance scale
            draft_length_ratio: Ratio of sequence to generate with AR model
            
        Returns:
            List of generated text samples
        """
        logger.info(f"Generating {num_samples} samples with length {seq_length}")
        
        # Set models to evaluation mode
        self.ar_model.eval()
        self.diffusion_model.eval()
        
        with torch.no_grad():
            # Generate draft with autoregressive model
            draft_tokens = self._generate_draft(
                prompt, seq_length, num_samples, 
                draft_length_ratio, temperature, top_k, top_p
            )
            
            # Refine with diffusion model
            refined_tokens = self._refine_with_diffusion(
                draft_tokens, seq_length, guidance_scale
            )
            
            # Decode tokens to text
            samples = self._decode_tokens(refined_tokens)
            
        return samples
    
    def _generate_draft(self, prompt, seq_length, num_samples, 
                       draft_length_ratio, temperature, top_k, top_p):
        """Generate draft tokens using autoregressive model"""
        draft_length = int(seq_length * draft_length_ratio)
        
        # Initialize with prompt or BOS token
        if prompt:
            prompt_tokens = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
            input_ids = prompt_tokens.repeat(num_samples, 1)
        else:
            input_ids = torch.full(
                (num_samples, 1), 
                self.tokenizer.bos_token_id, 
                device=self.device, 
                dtype=torch.long
            )
        
        # Generate tokens autoregressively
        for _ in tqdm(range(draft_length - input_ids.size(1)), desc="AR Drafting"):
            with torch.no_grad():
                # Get model predictions
                logits = self.ar_model(input_ids)
                next_token_logits = logits[:, -1, :] / temperature
                
                # Apply top-k/top-p filtering
                if top_k > 0:
                    top_k_values, _ = torch.topk(next_token_logits, top_k)
                    next_token_logits[next_token_logits < top_k_values[:, -1:]] = -float('inf')
                
                if top_p > 0.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # Shift the indices to the right to keep the first token above the threshold
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    next_token_logits[indices_to_remove] = -float('inf')
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to input
                input_ids = torch.cat([input_ids, next_token], dim=-1)
        
        return input_ids
    
    def _refine_with_diffusion(self, draft_tokens, seq_length, guidance_scale):
        """Refine draft tokens using diffusion process"""
        refine_steps = self.config.get('refine_steps', 50)
        
        # Convert draft tokens to embeddings
        draft_embeddings = self.diffusion_model.token_embedding(draft_tokens).float()
        
        # If we need to generate more tokens, initialize with random noise
        if seq_length > draft_tokens.size(1):
            random_embeddings = torch.randn(
                (draft_tokens.size(0), seq_length - draft_tokens.size(1), self.config['d_model']), 
                device=self.device
            )
            xt = torch.cat([draft_embeddings, random_embeddings], dim=1)
        else:
            xt = draft_embeddings
        
        # Reverse diffusion process
        for t in tqdm(reversed(range(refine_steps)), desc="Diffusion Refinement"):
            t_tensor = torch.full((xt.size(0),), t, device=self.device, dtype=torch.long)
            xt = self.diffusion.p_sample(
                self.diffusion_model, xt, t_tensor, guidance_scale=guidance_scale
            )
        
        # Convert embeddings back to tokens
        return self._embeddings_to_tokens(xt)
    
    def _embeddings_to_tokens(self, embeddings):
        """Convert embeddings to token IDs using nearest neighbor search"""
        embedding_matrix = self.diffusion_model.token_embedding.weight
        embeddings_flat = embeddings.view(-1, embeddings.size(-1))
        
        # Calculate distances to all token embeddings
        distances = torch.cdist(embeddings_flat, embedding_matrix)
        
        # Find nearest token for each embedding
        token_ids_flat = torch.argmin(distances, dim=-1)
        token_ids = token_ids_flat.view(embeddings.size(0), embeddings.size(1))
        
        return token_ids
    
    def _decode_tokens(self, tokens):
        """Decode token IDs to text"""
        samples = []
        for i in range(tokens.size(0)):
            # Convert to numpy and decode
            token_seq = tokens[i].cpu().numpy()
            text = self.tokenizer.decode(token_seq, skip_special_tokens=True)
            samples.append(text)
        
        return samples