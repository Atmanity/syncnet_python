import os
import torch
import numpy as np
from .base import BaseDataset
from PIL import Image
import torchaudio
import random
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm
from loguru import logger
import h5py

class RAVDESSDataset(BaseDataset):
    def __init__(
        self,
        root_dir,
        window_size=60,
        transform=None,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
        split='train',  # 'train' or 'val'
        train_ratio=0.9,  # Ratio for train split
        random_seed=42,  # For reproducible splits
        return_raw_frames=False,
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            window_size (int): Number of frames to sample in each window
            transform (callable, optional): Optional transform to be applied on video frames
            audio_transform (callable, optional): Optional transform to be applied on audio
            audio_sample_rate (int): Sample rate for audio
            fps (int): Frames per second of the video
            split (str): 'train' or 'val' to specify which split to use
            train_ratio (float): Ratio of data to use for training (default: 0.9)
            random_seed (int): Random seed for reproducible splits (default: 42)
        """
        self.h5_file_path = 'ravdess_preprocessed_audio.h5'
        super().__init__(
            root_dir,
            window_size,
            transform,
            audio_transform,
            audio_sample_rate,
            fps,
            split,
            train_ratio,
            random_seed,
            return_raw_frames,
        )

    # def index_dataset(self):
    #     all_subdirectories = []
    #     with h5py.File(self.h5_file_path, 'r') as f:
    #         for sample_id in f['r_s'].keys():
    #             all_subdirectories.append(sample_id)

    #     # Create reproducible train/val split
    #     random.seed(self.random_seed)
    #     random.shuffle(all_subdirectories)

    #     split_idx = int(len(all_subdirectories) * self.train_ratio)

    #     if self.split == 'train':
    #         self.subdirectories = all_subdirectories[:split_idx]
    #     elif self.split == 'val':
    #         self.subdirectories = all_subdirectories[split_idx:]
    #     else:
    #         raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

    #     print(f"Created {self.split} split with {len(self.subdirectories)} samples "
    #           f"(total samples: {len(all_subdirectories)})")

    def __getitem__(self, idx):
        subdir = self.subdirectories[idx]
        with h5py.File(self.h5_file_path, 'r') as f:
            r_s_data = f['r_s'][subdir][()]
            r_s = torch.from_numpy(r_s_data).float()
            audio_data = f['audio'][subdir][()]
            audio = torch.from_numpy(audio_data).float().squeeze(0)

        # Calculate maximum frame number for the window
        num_frame = r_s.shape[0]
        max_frame_num = num_frame - self.window_size - 1
        # Randomly select start frame number
        start_frame_num = random.randint(1, max_frame_num)

        # Extract video window
        r_s = r_s[start_frame_num : start_frame_num + self.window_size]
        # Extract audio segment corresponding to the video window
        start_sample = int(start_frame_num / self.fps * self.audio_sample_rate)
        end_sample = start_sample + int((self.window_size / self.fps) * self.audio_sample_rate)
        audio = audio[start_sample:end_sample]
        assert audio.shape[0] == int(self.window_size / self.fps * self.audio_sample_rate), f"subdir: {subdir}, audio.shape: {audio.shape}, sr: {self.audio_sample_rate}, start_sample: {start_sample}, end_sample: {end_sample}"

        if self.audio_transform:
            audio = self.audio_transform(audio)

        item = {
            'r_s': r_s,
            'audio': audio,
            'metadata': {
                'num_frame': r_s.shape[0],
            }
        }
        return item

    def get_metadata(self, subdir):
        return {}

class RAVDESSDatasetDeprecated(BaseDataset):
    def __init__(
        self,
        root_dir,
        window_size=60,
        transform=None,
        audio_transform=None,
        audio_sample_rate=16000,
        fps=25,
        split='train',  # 'train' or 'val'
        train_ratio=0.9,  # Ratio for train split
        random_seed=42,  # For reproducible splits
        return_raw_frames=False,
    ):
        """
        Args:
            root_dir (str): Root directory of the dataset
            window_size (int): Number of frames to sample in each window
            transform (callable, optional): Optional transform to be applied on video frames
            audio_transform (callable, optional): Optional transform to be applied on audio
            audio_sample_rate (int): Sample rate for audio
            fps (int): Frames per second of the video
            split (str): 'train' or 'val' to specify which split to use
            train_ratio (float): Ratio of data to use for training (default: 0.9)
            random_seed (int): Random seed for reproducible splits (default: 42)
        """
        self.h5_file_path = 'ravdess_preprocessed_optimized.h5'
        super().__init__(
            root_dir,
            window_size,
            transform,
            audio_transform,
            audio_sample_rate,
            fps,
            split,
            train_ratio,
            random_seed,
            return_raw_frames,
        )

    def get_sample_id(self, subdir: Path):
        sample_id = f"{subdir.parent.name}_{subdir.name}"
        return sample_id

    def index_dataset(self):
        # Get all subdirectories
        self.num_frames = {}

        # Group subdirectories by actor
        actor_groups = {}

        for actor_dir in sorted((self.root_dir / "cropped").glob('Actor_*')):
        # for actor_dir in [self.root_dir / "cropped" / "Actor_01"]:
            actor_name = actor_dir.name
            actor_groups[actor_name] = []

            for subdir in sorted(actor_dir.iterdir()):
                if subdir.is_dir():
                    num_frame = len(list(subdir.glob('*.jpg')))
                    if num_frame < self.window_size:
                        continue
                    actor_groups[actor_name].append(subdir)
                    self.num_frames[subdir] = num_frame

        # Create reproducible train/val split by actors
        random.seed(self.random_seed)
        actor_names = sorted(actor_groups.keys())
        random.shuffle(actor_names)

        split_idx = int(len(actor_names) * self.train_ratio)
        train_actors = actor_names[:split_idx]
        val_actors = actor_names[split_idx:]

        # Assign subdirectories based on actor split
        if self.split == 'train':
            self.subdirectories = [subdir for actor in train_actors for subdir in actor_groups[actor]]
        elif self.split == 'val':
            self.subdirectories = [subdir for actor in val_actors for subdir in actor_groups[actor]]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        logger.info(f"Created {self.split} split with {len(self.subdirectories)} samples from {len(train_actors if self.split == 'train' else val_actors)} actors "
              f"(total actors: {len(actor_names)}, train actors: {len(train_actors)}, val actors: {len(val_actors)})")
        logger.info(f"Train actors: {train_actors}")
        logger.info(f"Val actors: {val_actors}")

    def get_metadata(self, subdir):
        filename = subdir.name
        metadata_raw = filename.split('-')

        metadata = {
            'emotion': int(metadata_raw[2]),
            'intensity': int(metadata_raw[3]),
            'statement': int(metadata_raw[4]),
            'repetition': int(metadata_raw[5]),
            'actor': int(metadata_raw[6]),
        }
        return metadata
