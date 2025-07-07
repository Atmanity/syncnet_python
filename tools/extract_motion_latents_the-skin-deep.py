from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor
from PIL import Image
import h5py
from float.utils import extract_latents
import numpy as np
import os

class TheSkinDeepDatasetPreprocess(Dataset):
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
        for video_dir in sorted(self.root_dir.iterdir()):
            if video_dir.is_dir():
                for actor_dir in sorted(video_dir.iterdir()):
                    if actor_dir.is_dir() and actor_dir.name.startswith("listener"):
                        self.num_frames[actor_dir] = len(list(actor_dir.glob('*.jpg')))
                        for img_path in sorted(actor_dir.glob('*.jpg')):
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

def extract_latents_the_skin_deep(root_dir: str, output_path: str, batch_size: int = 128, rank: int = 0, world_size: int = 1):
    """Wrapper function that creates TheSkinDeep dataset and calls the shared extract_latents function."""
    dataset = TheSkinDeepDatasetPreprocess(root_dir, rank=rank, world_size=world_size)
    extract_latents(dataset, output_path, batch_size, rank, world_size)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Extract latents from The Skin Deep dataset')
    parser.add_argument('--root_dir', type=str, default="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/the_skip_deep/frames",
                        help='Root directory of the dataset')
    parser.add_argument('--output_path', type=str, default="the-skin-deep_latents.pth",
                        help='Output path for latents')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for processing')
    parser.add_argument('--rank', type=int, default=0,
                        help='Current GPU rank (0-indexed)')
    parser.add_argument('--world_size', type=int, default=1,
                        help='Total number of GPUs')

    args = parser.parse_args()

    extract_latents_the_skin_deep(
        root_dir=args.root_dir,
        output_path=args.output_path,
        batch_size=args.batch_size,
        rank=args.rank,
        world_size=args.world_size,
    )
