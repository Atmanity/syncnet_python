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
        wav2vec_model_path='./checkpoints/wav2vec2-base-960h',
        use_speaking_scores=False,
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
            wav2vec_model_path (str): Path to the wav2vec model
            use_speaking_scores (bool): Whether to use speaking scores (default: False)
        """
        self.hdf5_path = Path(root_dir) / 'ravdess_preprocessed.h5'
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
            wav2vec_model_path,
            use_speaking_scores,
        )

    def index_dataset(self):
        """
        Index the RAVDESS dataset by finding all video subdirectories with sufficient frames.
        RAVDESS dataset structure expected:
        root_dir/
        │   ├── actor1/
        │   │   ├── clip1.wav
        │   │   ├── clip2.wav
        │   │   ├── ...
        │   └── actor2/
        │       ├── clip1.wav
        │       ├── clip2.wav
        │       ├── ...
        └── ...
        """
        all_subdirs = []
        all_identities = []
        identities_chunk_num = {}
        with h5py.File(self.hdf5_path, 'r') as f:
            for sample_id in f['r_s'].keys():
                actor_id = '_'.join(sample_id.split('_')[:2])
                chunk_id = sample_id.split('_')[2]
                all_identities.append(actor_id)
                all_subdirs.append(f"{actor_id}/{chunk_id}")
                if actor_id not in identities_chunk_num:
                    identities_chunk_num[actor_id] = 0
                identities_chunk_num[actor_id] += 1
        all_identities = sorted(list(set(all_identities)))
        self.identities_chunk_num = identities_chunk_num

        # Create reproducible train/val split
        random.seed(self.random_seed)
        random.shuffle(all_identities)
        random.shuffle(all_subdirs)

        split_idx = int(len(all_identities) * self.train_ratio)

        if self.split == 'train':
            selected_identities = all_identities[:split_idx]
            self.subdirs = [x for x in all_subdirs if x.split('/')[0] in selected_identities]
        elif self.split == 'val':
            selected_identities = all_identities[split_idx:]
            self.subdirs = [x for x in all_subdirs if x.split('/')[0] in selected_identities]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        logger.info(f"Created {self.split} split with {len(selected_identities)} identities "
              f"(total identities: {len(all_identities)}, total chunks: {len(all_subdirs)})")
        logger.info(f"split: {self.split}, selected_identities: {selected_identities}")

    def __len__(self):
        return len(self.subdirs)

    def __getitem__(self, idx):
        chunk_path = self.subdirs[idx]
        actor_id = chunk_path.split('/')[0]
        chunk_name = chunk_path.split('/')[1]
        sample_id = f"{actor_id}_{chunk_name}"

        with h5py.File(self.hdf5_path, 'r') as f:
            audio = f['audio'][sample_id][:]
            audio = torch.from_numpy(audio).float().squeeze(0)
            r_s = f['r_s'][sample_id][:]
            r_s = torch.from_numpy(r_s).float()

        num_frame = r_s.shape[0]
        max_frame_num = num_frame - self.window_size - 1 # -1 because the last frame audio may be shorter than the window size
        start_frame_num = random.randint(0, max_frame_num)

        # Extract video window
        r_s = r_s[start_frame_num : start_frame_num + self.window_size]
        # Extract audio segment corresponding to the video window
        start_sample = int(start_frame_num / self.fps * self.audio_sample_rate)
        end_sample = start_sample + int((self.window_size / self.fps) * self.audio_sample_rate)
        audio = audio[start_sample:end_sample]
        assert audio.shape[0] == int(self.window_size / self.fps * self.audio_sample_rate), f"actor_id: {actor_id}, chunk_name: {chunk_name}, audio.shape: {audio.shape}, sr: {self.audio_sample_rate}, window_size: {self.window_size}, fps: {self.fps}"

        if self.audio_transform:
            audio = self.audio_transform(audio)

        item = {
            'r_s': r_s,
            'audio': audio,
            'metadata': {
                'num_frame': r_s.shape[0],
            }
        }
        if self.use_speaking_scores:
            item['speak_scores'] = torch.ones_like(r_s[:, :1])
        return item

    def get_metadata(self, subdir):
        return {}

    #     filename = subdir.name
    #     metadata_raw = filename.split('-')

    #     metadata = {
    #         'emotion': int(metadata_raw[2]),
    #         'intensity': int(metadata_raw[3]),
    #         'statement': int(metadata_raw[4]),
    #         'repetition': int(metadata_raw[5]),
    #         'actor': int(metadata_raw[6]),
    #     }
    #     return metadata
