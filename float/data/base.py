from torch.utils.data import Dataset
from pathlib import Path
import torch
import torchaudio
import random
from PIL import Image
from typing import Dict, Any
from transformers import Wav2Vec2FeatureExtractor
from collections import OrderedDict
import h5py

class BaseDataset(Dataset):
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
        self.root_dir = Path(root_dir)
        self.window_size = window_size
        self.transform = transform
        self.audio_transform = audio_transform
        self.audio_sample_rate = audio_sample_rate
        self.fps = fps
        self.split = split
        self.train_ratio = train_ratio
        self.random_seed = random_seed
        self.wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("checkpoints/wav2vec2-base-960h/", local_files_only=True)
        self.return_raw_frames = return_raw_frames

        self.index_dataset()

    def __len__(self):
        return len(self.subdirectories)

    def index_dataset(self):
        all_subdirectories = []
        with h5py.File(self.h5_file_path, 'r') as f:
            for sample_id in f['r_s'].keys():
                all_subdirectories.append(sample_id)

        # Create reproducible train/val split
        random.seed(self.random_seed)
        random.shuffle(all_subdirectories)

        split_idx = int(len(all_subdirectories) * self.train_ratio)

        if self.split == 'train':
            self.subdirectories = all_subdirectories[:split_idx]
        elif self.split == 'val':
            self.subdirectories = all_subdirectories[split_idx:]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        print(f"Created {self.split} split with {len(self.subdirectories)} samples "
              f"(total samples: {len(all_subdirectories)})")

    def get_metadata(self, subdir):
        pass

    def __getitem__(self, idx):
        pass
