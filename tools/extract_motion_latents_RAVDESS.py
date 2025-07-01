from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor
from PIL import Image
import h5py
from tqdm import tqdm
from float.models.FLOAT import Generator
import numpy as np
import os

class RAVDESSDatasetPreprocess(Dataset):
    def __init__(
        self,
        root_dir,
        rank=0,
        world_size=1,
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            rank (int): Current GPU rank (0-indexed)
            world_size (int): Total number of GPUs
        """
        self.root_dir = Path(root_dir)
        self.rank = rank
        self.world_size = world_size
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.index_dataset()

    def index_dataset(self):
        # Get all subdirectories and collect all image paths first
        all_img_paths = []
        self.num_frames = {}
        for actor_dir in sorted(self.root_dir.glob("Actor_*")):
            for video_dir in sorted(actor_dir.iterdir()):
                if video_dir.is_dir():
                    # Make sure to contain the videos containing audio
                    assert video_dir.name.startswith("01-"), f"Video directory {video_dir} does not start with 01-"
                    self.num_frames[video_dir] = len(list(video_dir.glob('*.jpg')))
                    for img_path in sorted(video_dir.glob('*.jpg')):
                        all_img_paths.append(img_path)

        # Partition the dataset based on rank and world_size
        total_samples = len(all_img_paths)
        samples_per_rank = total_samples // self.world_size
        start_idx = self.rank * samples_per_rank

        if self.rank == self.world_size - 1:  # Last rank gets any remaining samples
            end_idx = total_samples
        else:
            end_idx = start_idx + samples_per_rank

        self.img_paths = all_img_paths[start_idx:end_idx]

        print(f"Rank {self.rank}/{self.world_size}: Processing {len(self.img_paths)} samples (indices {start_idx}:{end_idx})")

        ### for debug
        # self.img_paths = self.img_paths[:len(self.img_paths)//10]

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        frame = Image.open(img_path)
        if self.transform:
            frame = self.transform(frame)
        return frame

    def __len__(self):
        return len(self.img_paths)

def extract_latents(root_dir: str, output_path: str, batch_size: int = 128, rank: int = 0, world_size: int = 1):
    state_dict = torch.load("checkpoints/float.pth")

    motion_autoencoder = Generator(size=512, style_dim=512, motion_dim=20)
    motion_autoencoder_state_dict = {k.replace("motion_autoencoder.", ""): v for k, v in state_dict.items() if k.startswith("motion_autoencoder.")}
    motion_autoencoder.load_state_dict(motion_autoencoder_state_dict)
    motion_autoencoder.cuda()
    motion_autoencoder.eval()

    dataset = RAVDESSDatasetPreprocess(root_dir, rank=rank, world_size=world_size)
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

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Extract latents from RAVDESS dataset')
    parser.add_argument('--root_dir', type=str, default="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/cropped_highres",
                        help='Root directory of the dataset')
    parser.add_argument('--output_path', type=str, default="ravdess_latents.pth",
                        help='Output path for latents')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for processing')
    parser.add_argument('--rank', type=int, default=0,
                        help='Current GPU rank (0-indexed)')
    parser.add_argument('--world_size', type=int, default=1,
                        help='Total number of GPUs')

    args = parser.parse_args()

    extract_latents(
        root_dir=args.root_dir,
        output_path=args.output_path,
        batch_size=args.batch_size,
        rank=args.rank,
        world_size=args.world_size,
    )
