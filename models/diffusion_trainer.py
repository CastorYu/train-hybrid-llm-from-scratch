# models/diffusion_trainer.py
import os
import time
import logging
from pathlib import Path
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from .autoregressive import AutoregressiveModel
from .diffusion import DiffusionModel, DiffusionProcess

logger = logging.getLogger(__name__)

class DiffusionTrainer:
    """Trainer for hybrid autoregressive-diffusion models with multi-GPU support"""

    def __init__(self, config: dict):
        self.config = config
        self.device = config['device']
        self.is_master = config.get('local_rank', 0) == 0

        # --- FIX: Initialize step counts as instance attributes ---
        self.ar_step_count = 0
        self.diffusion_step_count = 0
        # --- END FIX ---

        # Initialize models
        self.ar_model = AutoregressiveModel(
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],
            n_heads=config['n_heads'],
            n_layers=config['n_layers'],
            d_ff=config['d_ff'],
            max_seq_len=config['max_seq_len'],
            dropout=config['dropout']
        ).to(self.device)

        self.diffusion_model = DiffusionModel(
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],
            n_heads=config['n_heads'],
            n_layers=config['n_layers'],
            d_ff=config['d_ff'],
            max_seq_len=config['max_seq_len'],
            dropout=config['dropout'],
            num_diffusion_steps=config['num_diffusion_steps']
        ).to(self.device)

        # Wrap models with DDP if using multi-GPU
        if config.get('distributed', False):
            self.ar_model = DDP(
                self.ar_model,
                device_ids=[config['local_rank']],
                output_device=config['local_rank'],
                find_unused_parameters=True
            )

            self.diffusion_model = DDP(
                self.diffusion_model,
                device_ids=[config['local_rank']],
                output_device=config['local_rank'],
                find_unused_parameters=True
            )

        # Initialize diffusion process
        self.diffusion = DiffusionProcess(
            num_diffusion_steps=config['num_diffusion_steps'],
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],  # <--- ADD THIS LINE ---
            device=self.device,
            beta_schedule=config['beta_schedule']
        )

        # Initialize optimizers
        # Ensure learning_rate and weight_decay are floats (redundant if ConfigManager fix is applied)
        lr = float(config['learning_rate'])
        wd = float(config['weight_decay'])
        self.ar_optimizer = optim.AdamW(
            self.ar_model.parameters(),
            lr=lr,
            weight_decay=wd,
            fused=config.get('use_fused_optimizer', False)
        )

        self.diffusion_optimizer = optim.AdamW(
            self.diffusion_model.parameters(),
            lr=lr,
            weight_decay=wd,
            fused=config.get('use_fused_optimizer', False)
        )

        # Learning rate schedulers
        self.ar_scheduler = optim.lr_scheduler.LinearLR(
            self.ar_optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=config['warmup_steps']
        )

        self.diffusion_scheduler = optim.lr_scheduler.LinearLR(
            self.diffusion_optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=config['warmup_steps']
        )

        # Mixed precision training
        self.use_amp = self.device == 'cuda' and config['precision'] in ['fp16', 'bf16']
        # Note: torch.cuda.amp.autocast is deprecated, consider updating if needed.
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp and config['precision'] == 'fp16' else None

        # Loss function
        self.ar_loss_fn = nn.CrossEntropyLoss(ignore_index=config.get('pad_token_id', 0))

        if self.is_master:
            logger.info("Initialized diffusion trainer with multi-GPU support")

    def train(self, train_loader, val_loader, resume_checkpoint: Optional[str] = None):
        """Train the hybrid model with multi-GPU support"""
        start_step = 0
        start_epoch = 0

        # Resume from checkpoint if provided
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            start_step, start_epoch = self.load_checkpoint(resume_checkpoint)

        # Training loop
        total_steps = len(train_loader) * self.config['num_epochs']
        step = start_step
        epoch = start_epoch

        # --- FIX: Initialize combined_loss to avoid UnboundLocalError ---
        combined_loss = 0.0 # Default value
        # --- END FIX ---

        # Progress bar (only on master process)
        if self.is_master:
            progress_bar = tqdm(total=total_steps, initial=step, desc="Training", leave=True, ncols=100)

        try:
            for epoch in range(start_epoch, self.config['num_epochs']):
                if self.is_master:
                    logger.info(f"Starting epoch {epoch+1}/{self.config['num_epochs']}")

                # Set epoch for distributed sampler
                if self.config.get('distributed', False) and hasattr(train_loader, 'sampler'):
                    train_loader.sampler.set_epoch(epoch)

                for batch_idx, batch in enumerate(train_loader):
                    # Move batch to device
                    x_full = batch.to(self.device).long()

                    # Split into draft and refine parts
                    seq_len = x_full.shape[1]
                    draft_length = int(seq_len * self.config['draft_length_ratio'])
                    x_draft = x_full[:, :draft_length]

                    # Train autoregressive model
                    ar_loss = self._train_autoregressive(x_draft)

                    # Train diffusion model
                    diffusion_loss = self._train_diffusion(x_full, x_draft)

                    # Combined loss for logging
                    # --- FIX: Ensure combined_loss is always calculated ---
                    combined_loss = ar_loss + diffusion_loss
                    # --- END FIX ---

                    # Update progress bar (only on master process)
                    if self.is_master:
                        progress_bar.set_postfix({
                            'Epoch': f'{epoch+1}/{self.config["num_epochs"]}',
                            'AR Loss': f'{ar_loss:.4f}',
                            'Diff Loss': f'{diffusion_loss:.4f}',
                            'Combined': f'{combined_loss:.4f}'
                        })
                        progress_bar.update(1)

                    # Log training metrics (only on master process)
                    if self.is_master and step % self.config['log_interval'] == 0:
                        logger.info(
                            f"Step {step} | AR Loss: {ar_loss:.4f} | "
                            f"Diff Loss: {diffusion_loss:.4f} | Combined: {combined_loss:.4f}"
                        )

                    # Validation (only on master process)
                    if self.is_master and step % self.config['validation_interval'] == 0 and step > 0:
                        val_loss = self.validate(val_loader)
                        logger.info(f"Validation | Step {step} | Loss: {val_loss:.4f}")

                    # Checkpointing (only on master process)
                    if self.is_master and step % self.config['checkpoint_interval'] == 0 and step > 0:
                        self.save_checkpoint(step, epoch, combined_loss)

                    step += 1

                # End of epoch
                if self.is_master:
                    logger.info(f"Completed epoch {epoch+1}")

        except KeyboardInterrupt:
            if self.is_master:
                logger.info("Training interrupted by user")
        except Exception as e:
            logger.error(f"Training failed: {e}", exc_info=True)
            raise
        finally:
            if self.is_master:
                if 'progress_bar' in locals():
                    progress_bar.close()
                # Save final checkpoint
                # --- FIX: Use the potentially updated combined_loss or default ---
                self.save_checkpoint(step, epoch, combined_loss, final=True)
                # --- END FIX ---

    def _train_autoregressive(self, x_draft: torch.Tensor) -> float:
        """Train the autoregressive model on draft sequences"""
        self.ar_model.train()
        self.diffusion_model.eval()

        # Forward pass
        with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=(
            torch.float16 if self.config['precision'] == 'fp16' else torch.bfloat16
        )):
            logits = self.ar_model(x_draft[:, :-1])
            targets = x_draft[:, 1:]
            ar_loss = self.ar_loss_fn(
                logits.view(-1, self.config['vocab_size']),
                targets.reshape(-1)
            )
            ar_loss = ar_loss / self.config['gradient_accumulation_steps']

        # Backward pass
        if self.use_amp and self.scaler is not None:
            self.scaler.scale(ar_loss).backward()
        else:
            ar_loss.backward()

        # Gradient accumulation
        # --- FIX: Access step count via instance attribute ---
        # if (self._train_autoregressive.step_count + 1) % self.config['gradient_accumulation_steps'] == 0:
        if (self.ar_step_count + 1) % self.config['gradient_accumulation_steps'] == 0:
        # --- END FIX ---
            # Optimizer step
            if self.use_amp and self.scaler is not None:
                self.scaler.unscale_(self.ar_optimizer)
                torch.nn.utils.clip_grad_norm_(self.ar_model.parameters(), self.config['gradient_clip'])
                self.scaler.step(self.ar_optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.ar_model.parameters(), self.config['gradient_clip'])
                self.ar_optimizer.step()

            # Scheduler step
            self.ar_scheduler.step()

            # Zero gradients
            self.ar_optimizer.zero_grad()

        # --- FIX: Increment instance attribute step count ---
        # self._train_autoregressive.step_count += 1
        self.ar_step_count += 1
        # --- END FIX ---
        return ar_loss.item() * self.config['gradient_accumulation_steps']

    # --- REMOVED: Old step_count initialization for _train_autoregressive ---
    # _train_autoregressive.step_count = 0

    def _train_diffusion(self, x_full: torch.Tensor, x_draft: torch.Tensor) -> float:
        """Train the diffusion model on full sequences"""
        self.diffusion_model.train()
        self.ar_model.eval()

        # Generate draft with AR model
        with torch.no_grad():
            drafted_tokens = self._generate_draft(x_draft)
            x_drafted = torch.cat([drafted_tokens, x_full[:, x_draft.shape[1]:]], dim=1)

        # Sample timesteps
        t = self.diffusion.sample_timesteps(x_drafted.shape[0])

        # Get embeddings
        x0_embeddings = self.diffusion_model.token_embedding(x_drafted).float()

        # Sample noisy version
        xt, noise = self.diffusion.sample_xt(x0_embeddings, t)

        # Forward pass
        with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=(
            torch.float16 if self.config['precision'] == 'fp16' else torch.bfloat16
        )):
            model_output = self.diffusion_model(xt, t)
            noise_pred = model_output[:, :, :self.config['d_model']]
            diffusion_loss = nn.functional.mse_loss(noise_pred, noise, reduction='mean')
            diffusion_loss = diffusion_loss / self.config['gradient_accumulation_steps']

        # Backward pass
        if self.use_amp and self.scaler is not None:
            self.scaler.scale(diffusion_loss).backward()
        else:
            diffusion_loss.backward()

        # Gradient accumulation
        # --- FIX: Access step count via instance attribute ---
        # if (self._train_diffusion.step_count + 1) % self.config['gradient_accumulation_steps'] == 0:
        if (self.diffusion_step_count + 1) % self.config['gradient_accumulation_steps'] == 0:
        # --- END FIX ---
            # Optimizer step
            if self.use_amp and self.scaler is not None:
                self.scaler.unscale_(self.diffusion_optimizer)
                torch.nn.utils.clip_grad_norm_(self.diffusion_model.parameters(), self.config['gradient_clip'])
                self.scaler.step(self.diffusion_optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.diffusion_model.parameters(), self.config['gradient_clip'])
                self.diffusion_optimizer.step()

            # Scheduler step
            self.diffusion_scheduler.step()

            # Zero gradients
            self.diffusion_optimizer.zero_grad()

        # --- FIX: Increment instance attribute step count ---
        # self._train_diffusion.step_count += 1
        self.diffusion_step_count += 1
        # --- END FIX ---
        return diffusion_loss.item() * self.config['gradient_accumulation_steps']

    # --- REMOVED: Old step_count initialization for _train_diffusion ---
    # _train_diffusion.step_count = 0

    def _generate_draft(self, x_draft: torch.Tensor) -> torch.Tensor:
        """Generate draft tokens using the autoregressive model"""
        self.ar_model.eval()

        batch_size = x_draft.shape[0]
        draft_length = x_draft.shape[1]

        # Start with the initial tokens
        input_ids = x_draft[:, :1]  # Start with first token

        for i in range(draft_length - 1):
            with torch.no_grad():
                logits = self.ar_model(input_ids)
                next_token_logits = logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def validate(self, val_loader) -> float:
        """Run validation"""
        # --- FIX: Typo in method name ---
        # self.dusion_model.eval()
        self.diffusion_model.eval()
        # --- END FIX ---

        val_losses = []

        with torch.no_grad():
            for batch in val_loader:
                x_full = batch.to(self.device).long()

                # Split into draft and refine parts
                seq_len = x_full.shape[1]
                draft_length = int(seq_len * self.config['draft_length_ratio'])
                x_draft = x_full[:, :draft_length]

                # Autoregressive loss
                logits = self.ar_model(x_draft[:, :-1])
                targets = x_draft[:, 1:]
                ar_loss = self.ar_loss_fn(
                    logits.view(-1, self.config['vocab_size']),
                    targets.reshape(-1)
                )

                # Diffusion loss
                t = self.diffusion.sample_timesteps(x_full.shape[0])
                x0_embeddings = self.diffusion_model.token_embedding(x_full).float()
                xt, noise = self.diffusion.sample_xt(x0_embeddings, t)
                model_output = self.diffusion_model(xt, t)
                noise_pred = model_output[:, :, :self.config['d_model']]
                diffusion_loss = nn.functional.mse_loss(noise_pred, noise, reduction='mean')

                # Combined loss
                combined_loss = ar_loss.item() + diffusion_loss.item()
                val_losses.append(combined_loss)

        return sum(val_losses) / len(val_losses) if val_losses else 0.0

    def save_checkpoint(self, step: int, epoch: int, loss: float, final: bool = False):
        """Save training checkpoint with DDP support"""
        if not self.is_master:
            return  # Only save checkpoints on master process

        checkpoint_dir = Path(self.config['checkpoint_path'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if final:
            checkpoint_path = checkpoint_dir / 'hybrid_model_final.pt'
        else:
            checkpoint_path = checkpoint_dir / f'hybrid_model_step_{step}.pt'

        # Get state dict from DDP module if using multi-GPU
        ar_model_state = (
            self.ar_model.module.state_dict()
            if hasattr(self.ar_model, 'module')
            else self.ar_model.state_dict()
        )

        diffusion_model_state = (
            self.diffusion_model.module.state_dict()
            if hasattr(self.diffusion_model, 'module')
            else self.diffusion_model.state_dict()
        )

        checkpoint = {
            'step': step,
            'epoch': epoch,
            'loss': loss,
            'ar_model_state_dict': ar_model_state,
            'diffusion_model_state_dict': diffusion_model_state,
            'ar_optimizer_state_dict': self.ar_optimizer.state_dict(),
            'diffusion_optimizer_state_dict': self.diffusion_optimizer.state_dict(),
            'ar_scheduler_state_dict': self.ar_scheduler.state_dict(),
            'diffusion_scheduler_state_dict': self.diffusion_scheduler.state_dict(),
            'config': self.config,
        }

        if self.use_amp and self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")

        # Clean up old checkpoints
        if not final:
            self._cleanup_old_checkpoints(checkpoint_dir)

    def _cleanup_old_checkpoints(self, checkpoint_dir: Path):
        """Remove old checkpoints, keeping only the most recent ones"""
        checkpoints = list(checkpoint_dir.glob('hybrid_model_step_*.pt'))
        if len(checkpoints) > self.config['max_checkpoints']:
            checkpoints.sort(key=lambda x: x.stat().st_mtime)
            for old_checkpoint in checkpoints[:-self.config['max_checkpoints']]:
                old_checkpoint.unlink()
                logger.info(f"Removed old checkpoint: {old_checkpoint}")

    def load_checkpoint(self, checkpoint_path: str) -> Tuple[int, int]:
        """Load training checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Load state dicts, handling DDP wrapping
        if hasattr(self.ar_model, 'module'):
            self.ar_model.module.load_state_dict(checkpoint['ar_model_state_dict'])
        else:
            self.ar_model.load_state_dict(checkpoint['ar_model_state_dict'])

        if hasattr(self.diffusion_model, 'module'):
            self.diffusion_model.module.load_state_dict(checkpoint['diffusion_model_state_dict'])
        else:
            self.diffusion_model.load_state_dict(checkpoint['diffusion_model_state_dict'])

        self.ar_optimizer.load_state_dict(checkpoint['ar_optimizer_state_dict'])
        self.diffusion_optimizer.load_state_dict(checkpoint['diffusion_optimizer_state_dict'])
        self.ar_scheduler.load_state_dict(checkpoint['ar_scheduler_state_dict'])
        self.diffusion_scheduler.load_state_dict(checkpoint['diffusion_scheduler_state_dict'])

        if self.use_amp and self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        logger.info(f"Loaded checkpoint from step {checkpoint['step']}, epoch {checkpoint['epoch']}")
        return checkpoint['step'], checkpoint['epoch']

    def generate_samples(self, num_samples: int = 5, seq_length: int = 50) -> List[str]:
        """Generate text samples using the trained model"""
        self.ar_model.eval()
        self.diffusion_model.eval()

        # This would implement the full hybrid sampling process
        # For brevity, we'll just return placeholder text
        return [f"Sample text {i+1} from hybrid model" for i in range(num_samples)]
