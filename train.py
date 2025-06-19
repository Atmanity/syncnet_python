import os
import glob
import time
from float.models.FLOAT import FLOAT
from float.data.dataset import RAVDESSDataset
from float.options.train_options import TrainOptions
from torch.utils.data import DataLoader
from torchvision import transforms
import torch
from loguru import logger
import wandb
import math

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6):
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        self.current_step = 0
        
    def step(self):
        self.current_step += 1
        
        if self.current_step <= self.warmup_steps:
            # Warmup phase: linear increase
            lr = self.base_lr * (self.current_step / self.warmup_steps)
        else:
            # Cosine annealing phase
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
            
    def get_last_lr(self):
        return [self.optimizer.param_groups[0]['lr']]

def main():
    opt = TrainOptions().parse()
    opt.rank, opt.ngpus  = 0, 1
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ###
    opt.epochs = 2
    opt.batch_size = 2
    opt.exp_name = "lr_scheduler"
    ###
    logger.info(f"opt: {opt}")

    # Create checkpoint directory
    checkpoint_dir = f"checkpoints/{opt.exp_name}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Wandb
    wandb.init(project="float", name=f"float_{opt.exp_name}")
    # wandb.init(project="debug", name=f"float_{opt.exp_name}")

    # Data
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    logger.info(f"window_size: {int(opt.wav2vec_sec * opt.fps + opt.num_prev_frames)}")
    dataset = RAVDESSDataset(
        root_dir='/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/',
        window_size=int(opt.wav2vec_sec * opt.fps + opt.num_prev_frames),
        transform=transform,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
    )
    dataloader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True)
    logger.info(f"len(dataset): {len(dataset)}")

    # Model
    model = FLOAT(opt)
    state_dict = torch.load("checkpoints/float.pth")
    state_dict = {k.replace("motion_autoencoder.",""): v for k, v in state_dict.items() if "motion_autoencoder." in k}
    model.motion_autoencoder.load_state_dict(state_dict)
    model.fmt.train()
    model.audio_encoder.train()
    model.emotion_encoder.train()
    model.to(opt.device)
    model.fmt.initialize_weights()
    model.motion_autoencoder.requires_grad_(False)
    model.emotion_encoder.requires_grad_(False)

    # Optimizer
    # Combine FMT parameters and audio projection parameters
    optimizer_params = list(model.fmt.parameters()) + list(model.audio_encoder.audio_projection.parameters())

    if opt.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(optimizer_params, lr=opt.lr, weight_decay=opt.weight_decay)
    elif opt.optimizer == "Adam":
        optimizer = torch.optim.Adam(optimizer_params, lr=opt.lr)
    else:
        raise ValueError(f"Invalid optimizer: {opt.optimizer}")

    # Learning rate scheduler with warmup
    total_steps = len(dataloader) * opt.epochs
    warmup_steps = int(0.1 * total_steps)  # 10% of total steps for warmup
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps, total_steps, min_lr=opt.lr / 10.)
    
    logger.info(f"Total training steps: {total_steps}")
    logger.info(f"Warmup steps: {warmup_steps}")
    logger.info(f"Initial learning rate: {opt.lr}")

    # Initialize training state
    start_epoch = 0
    global_step = 0
    
    # Try to load existing checkpoint for resuming
    latest_checkpoint = None
    checkpoint_files = glob.glob(f"{checkpoint_dir}/*.pth")
    if checkpoint_files:
        checkpoint_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
        latest_checkpoint = checkpoint_files[-1]
        logger.info(f"Found existing checkpoint: {latest_checkpoint}")
        
        # Load checkpoint
        checkpoint = torch.load(latest_checkpoint, map_location=opt.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint['global_step']
        
        # Restore scheduler state
        if 'scheduler_state' in checkpoint:
            scheduler.current_step = checkpoint['scheduler_state']['current_step']
            logger.info(f"Restored scheduler state: step {scheduler.current_step}")
        
        logger.info(f"Resuming from epoch {start_epoch}, global step {global_step}")

    for epoch in range(start_epoch, opt.epochs):
        logger.info(f"Epoch {epoch+1}/{opt.epochs}")
        epoch_start_time = time.time()
        
        for batch_idx, batch in enumerate(dataloader):
            batch_start_time = time.time()
            
            # Time data loading and transfer
            data_load_start = time.time()
            frames, audio, metadata = batch['frames'], batch['audio'], batch['metadata']
            frames = frames.to(opt.device)
            audio = audio.to(opt.device)
            data_load_time = time.time() - data_load_start
            
            # Time forward pass
            forward_start = time.time()
            loss = model(frames, audio)
            forward_time = time.time() - forward_start
            
            # Time backward pass
            backward_start = time.time()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            backward_time = time.time() - backward_start
            
            # Update learning rate
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            
            total_batch_time = time.time() - batch_start_time
            
            # Log timing information every 10 batches
            if batch_idx % 10 == 0:
                logger.info(f"Batch {batch_idx}: data_load={data_load_time:.3f}s, forward={forward_time:.3f}s, backward={backward_time:.3f}s, total={total_batch_time:.3f}s, lr={current_lr:.6f}")
                wandb.log({
                    "global_step": global_step,
                    "lr": current_lr,
                })

            # Log step-level metrics
            global_step += 1

        epoch_time = time.time() - epoch_start_time
        logger.info(f"Epoch {epoch+1} completed in {epoch_time:.2f}s")
        
        # Log epoch-level metrics
        wandb.log({"epoch": epoch + 1, "epoch_time": epoch_time})
        
        # Save checkpoint with all necessary information for resuming
        checkpoint_path = f"{checkpoint_dir}/{epoch+1:03d}.pth"
        checkpoint = {
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state': {
                'current_step': scheduler.current_step
            },
            'opt': opt,
            'loss': loss.item() if 'loss' in locals() else None
        }
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Keep only the last 5 checkpoints
        checkpoint_files = glob.glob(f"{checkpoint_dir}/*.pth")
        checkpoint_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
        
        # Remove older checkpoints if we have more than 5
        if len(checkpoint_files) > 5:
            files_to_remove = checkpoint_files[:-5]
            for file_path in files_to_remove:
                try:
                    os.remove(file_path)
                    logger.info(f"Removed old checkpoint: {file_path}")
                except OSError as e:
                    logger.info(f"Error removing {file_path}: {e}")

if __name__ == "__main__":
    main()
