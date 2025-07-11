import torch
from .base import BaseDataset
import random
from pathlib import Path
from loguru import logger
import h5py

class Hallo3Dataset(BaseDataset):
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
        """
        self.hdf5_path = Path(root_dir) / 'hallo3_preprocessed.h5'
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
        )

    def index_dataset(self):
        """
        Index the Hallo3 dataset by finding all video subdirectories with sufficient frames.
        Hallo3 dataset structure expected:
        root_dir/
           ├── cropped_frames/
           │   ├── video_id_1/
           │   │   ├── frame1.jpg
           │   │   ├── frame2.jpg
           │   │   ├── ... 
           │   │   └── ...
           │   └── ...
           └── audios/
               ├── video_id_1.wav
               ├── video_id_2.wav
               ├── ...
        """
        all_subdirs = []
        with h5py.File(self.hdf5_path, 'r') as f:
            for sample_id in f['r_s'].keys():
                all_subdirs.append(f"{sample_id}")

        # Create reproducible train/val split
        random.seed(self.random_seed)
        random.shuffle(all_subdirs)

        split_idx = int(len(all_subdirs) * self.train_ratio)

        if self.split == 'train':
            self.subdirs = all_subdirs[:split_idx]
        elif self.split == 'val':
            self.subdirs = all_subdirs[split_idx:]
        else:
            raise ValueError(f"Split must be 'train' or 'val', got {self.split}")

        logger.info(f"Created {self.split} split with {len(self.subdirs)} samples "
              f"(total samples: {len(all_subdirs)})")
        logger.info(f"split: {self.split}, selected_subdirs: {self.subdirs}")

    def __len__(self):
        return len(self.subdirs)

    def __getitem__(self, idx):
        sample_id = self.subdirs[idx]

        with h5py.File(self.hdf5_path, 'r') as f:
            audio = f['audio'][sample_id][:]
            audio = torch.from_numpy(audio).float().squeeze(0)
            r_s = f['r_s'][sample_id][:]
            r_s = torch.from_numpy(r_s).float()

        num_frame = r_s.shape[0]
        if num_frame <= self.window_size + 2:
            start_frame_num = 0
        else:
            max_frame_num = num_frame - self.window_size - 1 # -1 because the last frame audio may be shorter than the window size
            start_frame_num = random.randint(0, max_frame_num)

        original_audio_length = audio.shape[0]

        # Extract video window
        r_s = r_s[start_frame_num : start_frame_num + self.window_size]
        # Extract audio segment corresponding to the video window
        start_sample = int(start_frame_num / self.fps * self.audio_sample_rate)
        end_sample = start_sample + int((self.window_size / self.fps) * self.audio_sample_rate)
        audio = audio[start_sample:end_sample]
        assert audio.shape[0] == int(self.window_size / self.fps * self.audio_sample_rate), f"sample_id: {sample_id}, num_frame: {num_frame}, start_frame_num: {start_frame_num}, original_audio_length: {original_audio_length}, start_sample: {start_sample}, end_sample: {end_sample}, audio.shape: {audio.shape}, sr: {self.audio_sample_rate}, window_size: {self.window_size}, fps: {self.fps}"

        if self.audio_transform:
            audio = self.audio_transform(audio)

        item = {
            'r_s': r_s,
            'audio': audio,
            'metadata': {
                'num_frame': r_s.shape[0],
                # 'video_id': sample_id,
            }
        }
        return item

    def get_metadata(self, subdir):
        return {}