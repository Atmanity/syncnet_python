import tempfile
import subprocess
import torch
import torchvision
import os
import math
from torch.utils.data import DataLoader
from tqdm import tqdm
from float.models.FLOAT import Generator

def save_video(vid_target_recon: torch.Tensor, video_path: str, audio_path: str, fps: int = 25) -> str:
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
        temp_filename = temp_video.name
        vid = vid_target_recon.permute(0, 2, 3, 1)
        vid = vid.detach().clamp(-1, 1).cpu()
        vid = ((vid + 1) / 2 * 255).type('torch.ByteTensor')
        torchvision.io.write_video(temp_filename, vid, fps=fps)
        if audio_path is not None:
            with open(os.devnull, 'wb') as f:
                command =  "ffmpeg -i {} -i {} -c:v copy -c:a aac {} -y".format(temp_filename, audio_path, video_path)
                subprocess.call(command, shell=True, stdout=f, stderr=f)
            if os.path.exists(video_path):
                os.remove(temp_filename)
        else:
            os.rename(temp_filename, video_path)
        return video_path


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

def extract_latents(dataset, output_path: str, batch_size: int = 128, rank: int = 0, world_size: int = 1):
    """
    Extract motion latents from a dataset using the FLOAT motion autoencoder.
    
    Args:
        dataset: Dataset object that yields image tensors
        output_path (str): Path to save the extracted latents
        batch_size (int): Batch size for processing
        rank (int): Current GPU rank (0-indexed)
        world_size (int): Total number of GPUs
    """
    state_dict = torch.load("checkpoints/float.pth")

    motion_autoencoder = Generator(size=512, style_dim=512, motion_dim=20)
    motion_autoencoder_state_dict = {k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")}
    motion_autoencoder.load_state_dict(motion_autoencoder_state_dict)
    motion_autoencoder.cuda()
    motion_autoencoder.eval()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    print(f"Rank {rank}: dataset size: {len(dataset)}")
    print(f"Rank {rank}: dataloader size: {len(dataloader)}")

    # Modify output path to include rank
    output_base, output_ext = os.path.splitext(output_path)
    rank_output_path = f"{output_base}_rank{rank}{output_ext}"

    total_num_frame = 0
    r_s_list = []
    with torch.no_grad():
        for idx, frames in tqdm(enumerate(dataloader), desc=f"Rank {rank}"):
            frames = frames.cuda(non_blocking=True)
            s_r, _, _ = motion_autoencoder.enc(frames, input_target=None)
            r_s_lambda = motion_autoencoder.enc.fc(s_r)
            r_s = motion_autoencoder.dec.direction(r_s_lambda)
            r_s_list.append(r_s.detach().cpu())
            total_num_frame += frames.shape[0]
            if idx % 1000 == 0:
                print(f"Rank {rank}: Processed {total_num_frame} frames")
                torch.save(torch.cat(r_s_list, dim=0), rank_output_path)

    r_s = torch.cat(r_s_list, dim=0)
    print(f"Rank {rank}: Final tensor shape: {r_s.shape}")
    torch.save(r_s, rank_output_path)
    print(f"Rank {rank}: Saved latents to {rank_output_path}")